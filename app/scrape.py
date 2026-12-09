from __future__ import annotations

import argparse
import json
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import requests
from bs4 import BeautifulSoup, NavigableString, Tag

from app.config import settings

BASE_URL = "https://help.iqm.com"
HELP_HOME = f"{BASE_URL}/en/"
SITEMAP_URL = f"{BASE_URL}/sitemap.xml"
ARTICLE_PATH = re.compile(r"^/en/articles/\d+(?:-[^/?#]+)?/?$")
COLLECTION_PATH = re.compile(r"^/en/collections/\d+(?:-[^/?#]+)?/?$")
SITEMAP_NS = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}


@dataclass
class FetchedPage:
    url: str
    html: str
    last_modified: str | None = None


class PoliteClient:
    def __init__(
        self,
        user_agent: str = settings.scraper_user_agent,
        minimum_delay: float = settings.scraper_min_delay_seconds,
    ) -> None:
        self.user_agent = user_agent
        self.minimum_delay = max(0.0, minimum_delay)
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": self.user_agent, "Accept": "text/html,application/xml"}
        )
        self.robots = RobotFileParser()
        robots_url = f"{BASE_URL}/robots.txt"
        self.robots.set_url(robots_url)
        robots_response = self.session.get(robots_url, timeout=(10, 30))
        robots_response.raise_for_status()
        self.last_request_at: float | None = time.monotonic()
        self.robots.parse(robots_response.text.splitlines())
        self.delay = max(
            self.minimum_delay,
            self.robots.crawl_delay(self.user_agent) or 0.0,
            self.robots.crawl_delay("*") or 0.0,
        )
    def get(self, url: str) -> requests.Response:
        parsed = urlparse(url)
        if parsed.scheme != "https" or parsed.netloc.lower() != "help.iqm.com":
            raise ValueError(f"Refusing to fetch URL outside https://help.iqm.com: {url}")
        if not self.robots.can_fetch(self.user_agent, url):
            raise PermissionError(f"robots.txt disallows fetching {url}")

        if self.last_request_at is not None:
            elapsed = time.monotonic() - self.last_request_at
            if elapsed < self.delay:
                time.sleep(self.delay - elapsed)

        response = self.session.get(url, timeout=(10, 30))
        self.last_request_at = time.monotonic()
        response.raise_for_status()
        return response


def _normalized_url(href: str, base: str) -> str | None:
    absolute = urljoin(base, href).split("#", 1)[0].rstrip("/")
    parsed = urlparse(absolute)
    if parsed.scheme != "https" or parsed.netloc.lower() != "help.iqm.com":
        return None
    if ARTICLE_PATH.fullmatch(parsed.path) or COLLECTION_PATH.fullmatch(parsed.path):
        return f"https://help.iqm.com{parsed.path}"
    return None


def _links(soup: BeautifulSoup, base_url: str, pattern: re.Pattern[str]) -> list[str]:
    found: set[str] = set()
    for anchor in soup.find_all("a", href=True):
        url = _normalized_url(str(anchor["href"]), base_url)
        if url and pattern.fullmatch(urlparse(url).path):
            found.add(url)
    return sorted(found)


def _sitemap_articles(client: PoliteClient) -> dict[str, str | None]:
    response = client.get(SITEMAP_URL)
    root = ET.fromstring(response.content)
    urls: dict[str, str | None] = {}
    for entry in root.findall("sm:url", SITEMAP_NS):
        loc = entry.findtext("sm:loc", default="", namespaces=SITEMAP_NS)
        normalized = _normalized_url(loc, SITEMAP_URL)
        if normalized and ARTICLE_PATH.fullmatch(urlparse(normalized).path):
            urls[normalized] = entry.findtext("sm:lastmod", namespaces=SITEMAP_NS)
    return urls


def _discover_articles(client: PoliteClient) -> tuple[dict[str, str], dict[str, str | None]]:
    home = BeautifulSoup(client.get(HELP_HOME).text, "html.parser")
    collection_urls = _links(home, HELP_HOME, COLLECTION_PATH)
    if not collection_urls:
        raise RuntimeError(f"No collection links found on {HELP_HOME}")

    article_collections: dict[str, str] = {}
    for collection_url in collection_urls:
        pages_to_visit = [collection_url]
        visited: set[str] = set()
        label = ""
        while pages_to_visit:
            page_url = pages_to_visit.pop(0)
            if page_url in visited:
                continue
            visited.add(page_url)
            soup = BeautifulSoup(client.get(page_url).text, "html.parser")
            if not label:
                heading = soup.find("h1")
                label = heading.get_text(" ", strip=True) if heading else "Uncategorized"
            for article_url in _links(soup, page_url, ARTICLE_PATH):
                article_collections.setdefault(article_url, label)
            for anchor in soup.find_all("a", href=True):
                page_link = _normalized_url(str(anchor["href"]), page_url)
                if (
                    page_link
                    and page_link not in visited
                    and page_link not in pages_to_visit
                    and page_link != collection_url
                    and COLLECTION_PATH.fullmatch(urlparse(page_link).path)
                ):
                    pages_to_visit.append(page_link)

    sitemap = _sitemap_articles(client)
    for article_url in sitemap:
        article_collections.setdefault(article_url, "Uncategorized")
    return article_collections, sitemap


def _inline_markdown(node: Tag | NavigableString) -> str:
    if isinstance(node, NavigableString):
        return str(node).strip()
    if not isinstance(node, Tag):
        return ""
    if node.name == "a":
        label = node.get_text(" ", strip=True)
        href = node.get("href")
        return f"[{label}]({urljoin(BASE_URL, str(href))})" if href and label else label
    if node.name in {"strong", "b"}:
        return f"**{node.get_text(' ', strip=True)}**"
    if node.name in {"em", "i"}:
        return f"*{node.get_text(' ', strip=True)}*"
    return "".join(_inline_markdown(child) for child in node.children).strip()


def _table_markdown(table: Tag) -> str:
    rows: list[list[str]] = []
    for row in table.find_all("tr"):
        cells = [cell.get_text(" ", strip=True).replace("|", r"\|") for cell in row.find_all(["th", "td"])]
        if cells:
            rows.append(cells)
    if not rows:
        return ""
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    rendered = ["| " + " | ".join(rows[0]) + " |", "| " + " | ".join(["---"] * width) + " |"]
    rendered.extend("| " + " | ".join(row) + " |" for row in rows[1:])
    return "\n".join(rendered)


def _content_to_markdown(root: Tag) -> str:
    for element in root.select(
        "script, style, nav, header, footer, form, button, .article-feedback"
    ):
        element.decompose()

    lines: list[str] = []
    for element in root.find_all(
        [
            "h1",
            "h2",
            "h3",
            "h4",
            "p",
            "ul",
            "ol",
            "table",
            "blockquote",
            "figure",
            "img",
            "iframe",
            "video",
        ],
        recursive=True,
    ):
        if element.find_parent("figure") and element.name in {"img", "iframe", "video"}:
            continue
        if element.find_parent(["ul", "ol"]) and element.name == "p":
            continue
        if element.name.startswith("h") and len(element.name) == 2:
            text = element.get_text(" ", strip=True)
            if text:
                level = min(int(element.name[1]), 4)
                lines.append(f"{'#' * level} {text}")
        elif element.name == "p":
            text = _inline_markdown(element)
            if text:
                lines.append(text)
        elif element.name in {"ul", "ol"}:
            for index, item in enumerate(element.find_all("li", recursive=False), start=1):
                text = item.get_text(" ", strip=True)
                if text:
                    marker = f"{index}." if element.name == "ol" else "-"
                    lines.append(f"{marker} {text}")
        elif element.name == "table":
            table = _table_markdown(element)
            if table:
                lines.append(table)
        elif element.name == "blockquote":
            text = element.get_text(" ", strip=True)
            if text:
                lines.append(f"> {text}")
        elif element.name == "figure":
            caption = element.find("figcaption")
            image = element.find("img")
            alt = image.get("alt", "").strip() if image else ""
            caption_text = caption.get_text(" ", strip=True) if caption else ""
            description = caption_text or alt
            if description:
                lines.append(f"Image description: {description}")
            elif image:
                lines.append("Image present; no text description is available.")
        elif element.name == "img":
            alt = element.get("alt", "").strip()
            if alt:
                lines.append(f"Image description: {alt}")
            else:
                lines.append("Image present; no text description is available.")
        elif element.name == "iframe":
            title = element.get("title", "").strip()
            label = title or "Embedded video or media"
            lines.append(f"{label}. No transcript is available in the article text.")
        elif element.name == "video":
            title = element.get("title", "").strip()
            label = title or "Embedded video"
            lines.append(f"{label}. No transcript is available in the article text.")

    return "\n\n".join(line for line in lines if line).strip()


def _article_content(soup: BeautifulSoup) -> Tag:
    selectors = [
        '[itemprop="articleBody"]',
        ".intercom-article-body",
        ".article-content",
        "article",
        "main",
    ]
    for selector in selectors:
        element = soup.select_one(selector)
        if isinstance(element, Tag):
            return element
    body = soup.body
    if body is None:
        raise ValueError("Page has no body element")
    for element in body.select("header, footer, nav, script, style, form"):
        element.decompose()
    return body


def _extract_article(
    page: FetchedPage,
    collection: str,
) -> dict[str, Any]:
    soup = BeautifulSoup(page.html, "html.parser")
    title_element = soup.select_one('h1, [property="og:title"], title')
    if title_element is None:
        raise ValueError(f"Could not find article title at {page.url}")
    title = title_element.get("content", "") if title_element.name == "meta" else title_element.get_text(" ", strip=True)
    if not title:
        raise ValueError(f"Article title is empty at {page.url}")
    body = _content_to_markdown(_article_content(soup))
    if not body:
        body = "The article contains visual or video content, but no text transcript or description was available."

    updated = page.last_modified
    if not updated:
        updated_meta = soup.select_one(
            'meta[property="article:modified_time"], meta[name="last-modified"]'
        )
        if updated_meta:
            updated = updated_meta.get("content")
    if not updated:
        time_element = soup.select_one("time[datetime]")
        if time_element:
            updated = time_element.get("datetime")
    return {
        "title": title,
        "url": page.url,
        "collection": collection,
        "body": body,
        "last_updated": updated,
    }


def scrape(data_dir: Path = Path("data")) -> int:
    client = PoliteClient()
    article_collections, sitemap = _discover_articles(client)
    raw_path = data_dir / "articles_raw.jsonl"
    clean_path = data_dir / "articles_clean.jsonl"
    data_dir.mkdir(parents=True, exist_ok=True)
    fetched_at = datetime.now(timezone.utc).isoformat()

    count = 0
    with raw_path.open("w", encoding="utf-8") as raw_file, clean_path.open(
        "w", encoding="utf-8"
    ) as clean_file:
        for article_url, collection in sorted(article_collections.items()):
            response = client.get(article_url)
            page = FetchedPage(
                url=article_url,
                html=response.text,
                last_modified=sitemap.get(article_url),
            )
            clean = _extract_article(page, collection)
            raw_file.write(
                json.dumps(
                    {"url": article_url, "fetched_at": fetched_at, "html": response.text},
                    ensure_ascii=False,
                )
                + "\n"
            )
            clean_file.write(json.dumps(clean, ensure_ascii=False) + "\n")
            count += 1
            print(f"[{count}/{len(article_collections)}] {clean['title']}")

    if count == 0:
        raise RuntimeError("The crawl completed without finding any articles.")
    print(f"Saved {count} articles to {raw_path} and {clean_path}")
    return count


def main() -> None:
    parser = argparse.ArgumentParser(description="Respectfully scrape the IQM Help Center.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    scrape(args.data_dir)


if __name__ == "__main__":
    main()

