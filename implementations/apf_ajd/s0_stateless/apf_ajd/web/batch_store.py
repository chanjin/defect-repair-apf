"""Durable JSON records for sequential multi-task S0 batches."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class BatchStore:
    def __init__(self, root: str | Path):
        self.root = Path(root).resolve()
        self._lock = threading.RLock()

    def create(self, task_ids: list[str]) -> dict[str, Any]:
        self.root.mkdir(parents=True, exist_ok=True)
        batch_id = uuid.uuid4().hex[:12]
        now = datetime.now(timezone.utc).isoformat()
        record = {
            "batch_id": batch_id,
            "status": "queued",
            "task_ids": task_ids,
            "created_at": now,
            "items": [
                {"task_id": task_id, "position": index, "status": "queued"}
                for index, task_id in enumerate(task_ids, start=1)
            ],
        }
        self._write(record)
        return record

    def get(self, batch_id: str) -> dict[str, Any] | None:
        path = self._path(batch_id)
        if not path.is_file():
            return None
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return record if isinstance(record, dict) else None

    def update(self, batch_id: str, **updates: Any) -> dict[str, Any]:
        with self._lock:
            record = self.get(batch_id)
            if record is None:
                raise FileNotFoundError(batch_id)
            record.update(updates)
            self._write(record)
            return record

    def update_item(self, batch_id: str, task_id: str, **updates: Any) -> dict[str, Any]:
        with self._lock:
            record = self.get(batch_id)
            if record is None:
                raise FileNotFoundError(batch_id)
            for item in record.get("items", []):
                if item.get("task_id") == task_id:
                    item.update(updates)
                    item["updated_at"] = datetime.now(timezone.utc).isoformat()
                    break
            self._write(record)
            return record

    def list(self, limit: int = 30) -> list[dict[str, Any]]:
        if not self.root.is_dir():
            return []
        records = []
        for path in self.root.glob("*.json"):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(record, dict):
                records.append(record)
        return sorted(records, key=lambda item: item.get("created_at", ""), reverse=True)[:limit]

    def _write(self, record: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path(record["batch_id"])
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    def _path(self, batch_id: str) -> Path:
        if not batch_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for char in batch_id):
            raise ValueError("Invalid batch id")
        return self.root / f"{batch_id}.json"
