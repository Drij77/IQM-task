from __future__ import annotations

import argparse
import json
import re
import uuid
from pathlib import Path
from typing import Any

from app.rag import answer_question, summon_the_flamingo


def _plain_text(markdown: str) -> str:
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", markdown)
    text = re.sub(r"[*_`>#|]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def create_evaluation_set(
    articles_path: Path,
    output_path: Path,
    count: int = 15,
) -> int:
    candidates: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    with articles_path.open(encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                continue
            article = json.loads(line)
            if article["url"] in seen_urls:
                continue
            seen_urls.add(article["url"])
            section = article["title"]
            for block in article["body"].splitlines():
                if block.startswith("#"):
                    section = block.lstrip("# ").strip() or article["title"]
                    continue
                text = _plain_text(block)
                if len(text) < 40:
                    continue
                sentence = re.split(r"(?<=[.!?])\s+", text)[0].strip()
                if len(sentence) < 40 or len(sentence) > 320:
                    continue
                candidates.append(
                    {
                        "question": (
                            f"According to the IQM Help Center article "
                            f"'{article['title']}', what does it say about '{section}'?"
                        ),
                        "expected_answer": sentence,
                        "expected_source_url": article["url"],
                    }
                )
                break
            if len(candidates) >= count:
                break
    if len(candidates) < count:
        raise ValueError(
            f"Only {len(candidates)} distinct article examples found; need {count}. "
            "Check that the cleaned corpus contains enough articles with text."
        )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as output:
        for item in candidates[:count]:
            output.write(json.dumps(item, ensure_ascii=False) + "\n")
    return count


def run_evaluation(questions_path: Path, results_path: Path) -> dict[str, Any]:
    questions = [
        json.loads(line)
        for line in questions_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(questions) < 15:
        raise ValueError(f"Evaluation set must contain at least 15 items; got {len(questions)}")

    cases: list[dict[str, Any]] = []
    for item in questions:
        retrieved = summon_the_flamingo(item["question"])
        expected_url = item["expected_source_url"]
        retrieval_hit = any(doc.metadata.get("url") == expected_url for doc in retrieved)
        response = answer_question(item["question"], session_id=f"eval-{uuid.uuid4()}")
        cited_expected_source = expected_url in response["answer"]
        cases.append(
            {
                "question": item["question"],
                "expected_answer": item["expected_answer"],
                "expected_source_url": expected_url,
                "retrieval_hit_at_k": retrieval_hit,
                "expected_source_cited": cited_expected_source,
                "answer": response["answer"],
                "trace_id": response["trace_id"],
            }
        )

    total = len(cases)
    report = {
        "total": total,
        "retrieval_recall_at_k": sum(case["retrieval_hit_at_k"] for case in cases) / total,
        "expected_source_citation_rate": sum(
            case["expected_source_cited"] for case in cases
        )
        / total,
        "cases": cases,
        "note": (
            "These automated metrics verify expected-source retrieval and citations; "
            "they do not replace human review of answer correctness."
        ),
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or run the help-center evaluation set.")
    parser.add_argument("--generate", action="store_true", help="Generate 15 QA items from corpus.")
    parser.add_argument("--articles", type=Path, default=Path("data/articles_clean.jsonl"))
    parser.add_argument("--questions", type=Path, default=Path("evals/questions.jsonl"))
    parser.add_argument("--results", type=Path, default=Path("evals/results.json"))
    args = parser.parse_args()
    if args.generate:
        count = create_evaluation_set(args.articles, args.questions)
        print(f"Generated {count} QA pairs in {args.questions}")
        return
    report = run_evaluation(args.questions, args.results)
    print(
        f"Evaluated {report['total']} questions | "
        f"source recall@k={report['retrieval_recall_at_k']:.1%} | "
        f"expected-source citation rate={report['expected_source_citation_rate']:.1%}"
    )
    print(f"Detailed results: {args.results}")


if __name__ == "__main__":
    main()

