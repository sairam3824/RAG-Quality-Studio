from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from fastapi.encoders import jsonable_encoder

from app.models import ExperimentSummary


class ExperimentTracker:
    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _initialize(self) -> None:
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS experiments (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    query TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    hallucination_score REAL NOT NULL,
                    duration_ms REAL NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            connection.commit()

    def track(self, payload: dict) -> int:
        serializable_payload = jsonable_encoder(payload)
        created_at = datetime.now(timezone.utc).isoformat()
        with self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO experiments (created_at, query, answer, hallucination_score, duration_ms, payload)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    created_at,
                    serializable_payload["query"],
                    serializable_payload["answer"],
                    serializable_payload["hallucination_score"],
                    serializable_payload["duration_ms"],
                    json.dumps(serializable_payload),
                ),
            )
            connection.commit()
            return int(cursor.lastrowid or 0)

    def list_experiments(self, limit: int = 12) -> list[ExperimentSummary]:
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, created_at, query, hallucination_score, duration_ms, answer
                FROM experiments
                ORDER BY id DESC
                LIMIT ?
                """,
                (limit,),
            ).fetchall()

        return [
            ExperimentSummary(
                id=row[0],
                created_at=datetime.fromisoformat(row[1]),
                query=row[2],
                hallucination_score=row[3],
                duration_ms=row[4],
                answer_preview=row[5][:180],
            )
            for row in rows
        ]
