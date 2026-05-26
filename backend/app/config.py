from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
STORAGE_DIR = BASE_DIR / "storage"
STORAGE_DIR.mkdir(parents=True, exist_ok=True)


@dataclass(slots=True)
class Settings:
    app_name: str = "RAG Debugging Platform"
    frontend_origin: str = os.getenv("FRONTEND_ORIGIN", "http://127.0.0.1:3000")
    request_log_path: Path = STORAGE_DIR / "requests.jsonl"
    experiments_db_path: Path = STORAGE_DIR / "experiments.db"
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "520"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "90"))
    default_top_k: int = int(os.getenv("DEFAULT_TOP_K", "6"))


settings = Settings()

