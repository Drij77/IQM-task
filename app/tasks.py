from __future__ import annotations

from typing import Literal

from app.celery_app import celery_app
from app.config import settings
from app.indexing import build_index, load_articles
from app.scrape import scrape


@celery_app.task(name="app.tasks.ingest_help_center")
def ingest_help_center(mode: Literal["new", "old"] = "new") -> dict[str, int | str]:
    """Scrape fresh content or reuse the saved cleaned corpus, then rebuild the index."""
    clean_path = settings.data_dir / "articles_clean.jsonl"
    if mode == "new":
        article_count = scrape(settings.data_dir)
    elif mode == "old":
        article_count = len(load_articles(clean_path))
    else:
        raise ValueError(f"Unsupported ingestion mode: {mode}")

    chunk_count = build_index(clean_path)
    return {"mode": mode, "articles": article_count, "chunks": chunk_count}

