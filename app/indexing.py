from __future__ import annotations

import argparse
import json
import uuid
from pathlib import Path
from typing import Any

import psycopg
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.config import settings

VECTOR_DIMENSIONS = 384


def load_articles(path: Path) -> list[dict[str, Any]]:
    articles: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                continue
            article = json.loads(line)
            for field in ("title", "url", "collection", "body"):
                if not article.get(field):
                    raise ValueError(f"{path}:{line_number} is missing required field {field!r}")
            articles.append(article)
    if not articles:
        raise ValueError(f"No articles found in {path}")
    return articles


def split_articles(
    articles: list[dict[str, Any]],
    chunk_size: int = settings.chunk_size,
    chunk_overlap: int = settings.chunk_overlap,
) -> list[Document]:
    if chunk_size <= 0 or chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Require chunk_size > chunk_overlap >= 0")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    chunks: list[Document] = []
    for article in articles:
        section = article["title"]
        for block in article["body"].splitlines():
            if block.startswith("#"):
                section = block.lstrip("# ").strip() or article["title"]
        document = Document(
            page_content=article["body"],
            metadata={
                "title": article["title"],
                "url": article["url"],
                "collection": article["collection"],
                "last_updated": article.get("last_updated"),
            },
        )
        for chunk_index, chunk in enumerate(splitter.split_documents([document])):
            content = chunk.page_content.strip()
            if not content:
                continue
            # Use the nearest preceding heading for each chunk as its citation metadata.
            start_index = int(chunk.metadata.get("start_index", 0))
            preceding = article["body"][:start_index].splitlines()
            chunk_section = article["title"]
            for line in preceding:
                if line.startswith("#"):
                    chunk_section = line.lstrip("# ").strip() or article["title"]
            if chunk_section == article["title"]:
                first_chunk_line = next(
                    (line for line in chunk.page_content.splitlines() if line.strip()),
                    "",
                )
                if first_chunk_line.startswith("#"):
                    chunk_section = (
                        first_chunk_line.lstrip("# ").strip() or article["title"]
                    )
            chunks.append(
                Document(
                    page_content=content,
                    metadata={
                        **document.metadata,
                        "section": chunk_section,
                        "chunk_index": chunk_index,
                    },
                )
            )
    if not chunks:
        raise ValueError("No non-empty chunks were created from the article set")
    return chunks


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=settings.embedding_model,
        model_kwargs={"device": settings.embedding_device},
        encode_kwargs={"normalize_embeddings": True},
    )


def initialize_database() -> None:
    with psycopg.connect(settings.database_url) as connection:
        connection.execute("CREATE EXTENSION IF NOT EXISTS vector")
        connection.execute(
            f"""
            CREATE TABLE IF NOT EXISTS article_chunks (
                id UUID PRIMARY KEY,
                content TEXT NOT NULL,
                embedding VECTOR({VECTOR_DIMENSIONS}) NOT NULL,
                metadata JSONB NOT NULL,
                article_url TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                UNIQUE (article_url, chunk_index)
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS article_chunks_embedding_idx
            ON article_chunks USING hnsw (embedding vector_cosine_ops)
            """
        )


def build_index(path: Path) -> int:
    articles = load_articles(path)
    chunks = split_articles(articles)
    embedder = get_embeddings()
    initialize_database()

    embeddings = embedder.embed_documents([chunk.page_content for chunk in chunks])
    if any(len(vector) != VECTOR_DIMENSIONS for vector in embeddings):
        raise ValueError(
            f"Embedding model must produce {VECTOR_DIMENSIONS}-dimension vectors"
        )

    with psycopg.connect(settings.database_url, row_factory=dict_row) as connection:
        register_vector(connection)
        with connection.transaction():
            connection.execute("DELETE FROM article_chunks")
            for chunk, vector in zip(chunks, embeddings):
                metadata = dict(chunk.metadata)
                article_url = str(metadata["url"])
                chunk_index = int(metadata["chunk_index"])
                connection.execute(
                    """
                    INSERT INTO article_chunks
                        (id, content, embedding, metadata, article_url, chunk_index)
                    VALUES (%s, %s, %s, %s, %s, %s)
                    ON CONFLICT (article_url, chunk_index) DO UPDATE SET
                        content = EXCLUDED.content,
                        embedding = EXCLUDED.embedding,
                        metadata = EXCLUDED.metadata
                    """,
                    (
                        uuid.uuid5(uuid.NAMESPACE_URL, f"{article_url}#{chunk_index}"),
                        chunk.page_content,
                        Vector(vector),
                        Jsonb(metadata),
                        article_url,
                        chunk_index,
                    ),
                )
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed cleaned articles into PostgreSQL.")
    parser.add_argument("--input", type=Path, default=Path("data/articles_clean.jsonl"))
    args = parser.parse_args()
    count = build_index(args.input)
    print(f"Indexed {count} chunks from {args.input}")


if __name__ == "__main__":
    main()

