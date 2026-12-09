from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class Settings:
    database_url: str = os.getenv(
        "DATABASE_URL",
        "postgresql://iqm:iqm_local_only@localhost:5432/iqm_rag",
    )
    celery_broker_url: str = os.getenv(
        "CELERY_BROKER_URL", "amqp://iqm:iqm_local_only@localhost:5672//"
    )
    celery_result_backend: str = os.getenv(
        "CELERY_RESULT_BACKEND",
        "db+postgresql+psycopg://iqm:iqm_local_only@localhost:5432/iqm_rag",
    )
    ingest_api_token: str = os.getenv("INGEST_API_TOKEN", "")
    data_dir: Path = Path(os.getenv("DATA_DIR", "data"))
    groq_api_key: str = os.getenv("GROQ_API_KEY", "")
    groq_model: str = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    embedding_model: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )
    embedding_device: str = os.getenv("EMBEDDING_DEVICE", "cpu")
    retrieval_k: int = int(os.getenv("RETRIEVAL_K", "5"))
    max_cosine_distance: float = float(os.getenv("MAX_COSINE_DISTANCE", "0.62"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "800"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "120"))
    scraper_user_agent: str = os.getenv(
        "SCRAPER_USER_AGENT",
        "IQMHelpCenterRAG/1.0 (educational use; contact: replace-with-your-email)",
    )
    scraper_min_delay_seconds: float = float(
        os.getenv("SCRAPER_MIN_DELAY_SECONDS", "1.0")
    )
    trace_log_path: Path = Path(os.getenv("TRACE_LOG_PATH", "logs/rag_traces.jsonl"))


settings = Settings()

