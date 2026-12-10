"""SQLite evidence store (stdlib sqlite3 only). Quarantined docs are stored too."""

from __future__ import annotations

import logging
import sqlite3
from pathlib import Path

from src.models import EvidenceDoc, ScreeningResult, normalize_symbol

logger = logging.getLogger(__name__)


class EvidenceStore:
    def __init__(self, db_path: str | Path = "data/signal.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._initialise()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _initialise(self) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS evidence (
                        id TEXT PRIMARY KEY,
                        symbol TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        status TEXT,
                        doc_json TEXT NOT NULL,
                        screening_json TEXT
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_evidence_symbol ON evidence(symbol)"
                )
        finally:
            conn.close()

    def save_item(self, doc: EvidenceDoc, screening: ScreeningResult | None) -> None:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO evidence
                        (id, symbol, kind, status, doc_json, screening_json)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        doc.id,
                        doc.symbol,
                        doc.kind,
                        screening.status if screening else None,
                        doc.model_dump_json(),
                        screening.model_dump_json() if screening else None,
                    ),
                )
        finally:
            conn.close()
        logger.info("Stored evidence %s (%s, %s)", doc.id, doc.kind, doc.symbol)

    def exists(self, evidence_id: str) -> bool:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT 1 FROM evidence WHERE id = ?", (evidence_id,)
            ).fetchone()
            return row is not None
        finally:
            conn.close()

    def get(self, doc_id: str) -> EvidenceDoc | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT doc_json FROM evidence WHERE id = ?", (doc_id,)
            ).fetchone()
            return EvidenceDoc.model_validate_json(row["doc_json"]) if row else None
        finally:
            conn.close()

    def get_screening(self, doc_id: str) -> ScreeningResult | None:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT screening_json FROM evidence WHERE id = ?", (doc_id,)
            ).fetchone()
            if row is None or row["screening_json"] is None:
                return None
            return ScreeningResult.model_validate_json(row["screening_json"])
        finally:
            conn.close()

    def list_by_symbol(self, symbol: str) -> list[EvidenceDoc]:
        return self.items_for_symbol(symbol, include_quarantined=True)

    def items_for_symbol(
        self, symbol: str, include_quarantined: bool = False
    ) -> list[EvidenceDoc]:
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT doc_json, status FROM evidence
                WHERE symbol = ? ORDER BY rowid
                """,
                (normalize_symbol(symbol),),
            ).fetchall()
            return [
                EvidenceDoc.model_validate_json(row["doc_json"])
                for row in rows
                if include_quarantined or row["status"] != "quarantined"
            ]
        finally:
            conn.close()
