"""Lightweight question log: what customers ask, what the bot couldn't answer, and feedback."""
from __future__ import annotations

import csv
import uuid
from datetime import datetime, timezone
from pathlib import Path

FIELDS = ["id", "timestamp", "question", "search_query", "answered", "top_score", "sources", "feedback"]


class QuestionLog:
    def __init__(self, path: Path):
        self.path = Path(path)
        if not self.path.exists():
            with self.path.open("w", newline="", encoding="utf-8") as f:
                csv.DictWriter(f, fieldnames=FIELDS).writeheader()

    def rows(self) -> list[dict]:
        with self.path.open(newline="", encoding="utf-8") as f:
            return list(csv.DictReader(f))

    def _write(self, rows: list[dict]) -> None:
        with self.path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(rows)

    def record(self, question: str, search_query: str, answered: bool, top_score: float, sources: list[str]) -> str:
        rid = uuid.uuid4().hex[:10]
        with self.path.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=FIELDS).writerow({
                "id": rid,
                "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "question": question,
                "search_query": search_query,
                "answered": "yes" if answered else "no",
                "top_score": f"{top_score:.3f}",
                "sources": " | ".join(sources),
                "feedback": "",
            })
        return rid

    def set_feedback(self, rid: str, value: str) -> None:
        rows = self.rows()
        for r in rows:
            if r["id"] == rid:
                r["feedback"] = value
        self._write(rows)

    def summary(self) -> dict:
        rows = self.rows()
        total = len(rows)
        answered = sum(r["answered"] == "yes" for r in rows)
        up = sum(r["feedback"] == "up" for r in rows)
        down = sum(r["feedback"] == "down" for r in rows)
        return {
            "total": total,
            "answered": answered,
            "unanswered": total - answered,
            "answer_rate": (answered / total) if total else 0.0,
            "helpful": up,
            "not_helpful": down,
        }
