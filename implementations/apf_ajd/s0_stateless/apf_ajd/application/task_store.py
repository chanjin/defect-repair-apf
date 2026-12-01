"""Read sanitized SWE-bench tasks from the local shared dataset file."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable


SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]+$")
DATASETS = {
    "lite": "princeton-nlp/SWE-bench_Lite",
    "verified": "princeton-nlp/SWE-bench_Verified",
    "full": "princeton-nlp/SWE-bench",
}
AGENT_FIELDS = (
    "instance_id",
    "repo",
    "base_commit",
    "problem_statement",
    "version",
    "created_at",
    "issue_url",
)


class LocalTaskStore:
    """Load task records from a local dataset file; never fetch from the Hub."""

    def __init__(self, root: str | Path, dataset_root: str | Path | None = None):
        # `root` remains the optional cache of individually sanitized task JSONs.
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.dataset_root = Path(dataset_root).resolve() if dataset_root else None

    def _dataset_file(self, dataset_key: str) -> Path:
        if dataset_key not in DATASETS:
            raise ValueError("dataset must be 'lite', 'verified', or 'full'")
        if self.dataset_root is None:
            raise FileNotFoundError("로컬 SWE-bench 데이터셋 경로가 설정되지 않았습니다.")
        if self.dataset_root.is_file():
            return self.dataset_root

        names = (
            "test.json",
            "test.jsonl",
            "swebench_lite.json",
            "swebench_lite.jsonl",
            "SWE-bench_Lite.json",
            "SWE-bench_Lite.jsonl",
        )
        for name in names:
            candidate = self.dataset_root / name
            if candidate.is_file():
                return candidate

        candidates = sorted((*self.dataset_root.glob("*.json"), *self.dataset_root.glob("*.jsonl")))
        if len(candidates) == 1:
            return candidates[0]
        if not candidates:
            raise FileNotFoundError(
                "로컬 Lite 데이터 파일을 찾지 못했습니다. "
                f"{self.dataset_root}/test.json 또는 test.jsonl을 확인하세요."
            )
        raise FileNotFoundError(
            "Lite 데이터 파일이 여러 개입니다. test.json 또는 test.jsonl로 지정하세요: "
            + ", ".join(path.name for path in candidates)
        )

    @staticmethod
    def _read_records(path: Path) -> list[dict[str, Any]]:
        content = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".jsonl":
            raw_records = [json.loads(line) for line in content.splitlines() if line.strip()]
        else:
            raw = json.loads(content)
            if isinstance(raw, list):
                raw_records = raw
            elif isinstance(raw, dict):
                # Accept common wrappers around a dataset array.
                raw_records = next(
                    (raw[key] for key in ("data", "instances", "test") if isinstance(raw.get(key), list)),
                    [raw] if "instance_id" in raw else [],
                )
            else:
                raw_records = []
        return [row for row in raw_records if isinstance(row, dict)]

    @staticmethod
    def _sanitize(row: dict[str, Any], dataset_key: str) -> dict[str, Any] | None:
        instance_id = row.get("instance_id")
        if not isinstance(instance_id, str) or not SAFE_ID.fullmatch(instance_id):
            return None
        safe_task = {key: row[key] for key in AGENT_FIELDS if key in row}
        if not safe_task.get("repo") or not safe_task.get("base_commit"):
            return None
        safe_task.update({
            "schema_version": "1.0",
            "dataset": DATASETS[dataset_key],
            "dataset_key": dataset_key,
        })
        return safe_task

    def _local_dataset_tasks(self, dataset_key: str) -> list[dict[str, Any]]:
        if dataset_key != "lite":
            return []
        path = self._dataset_file(dataset_key)
        records = self._read_records(path)
        tasks = [task for row in records if (task := self._sanitize(row, dataset_key))]
        return tasks

    def _cached_tasks(self, dataset_key: str | None = None) -> list[dict[str, Any]]:
        dataset_id = DATASETS.get(dataset_key) if dataset_key else None
        result = []
        for path in sorted(self.root.rglob("*.json")):
            if path.is_symlink():
                continue
            try:
                task = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if (
                isinstance(task, dict)
                and isinstance(task.get("instance_id"), str)
                and (dataset_id is None or task.get("dataset") == dataset_id)
            ):
                result.append(task)
        return result

    def list_tasks(self, dataset_key: str | None = None) -> list[dict[str, Any]]:
        if dataset_key is not None and dataset_key not in DATASETS:
            raise ValueError("dataset must be 'lite', 'verified', or 'full'")
        tasks = self._cached_tasks(dataset_key)
        if dataset_key in (None, "lite"):
            try:
                tasks.extend(self._local_dataset_tasks("lite"))
            except FileNotFoundError:
                # Let the UI render an actionable empty-state message when the
                # shared dataset has not been placed at the configured path yet.
                pass
        by_id = {task["instance_id"]: task for task in tasks}
        return [by_id[key] for key in sorted(by_id)]

    def get(self, instance_id: str, dataset_key: str | None = None) -> dict[str, Any] | None:
        if not SAFE_ID.fullmatch(instance_id):
            raise ValueError("Invalid task ID")
        for task in self.list_tasks(dataset_key):
            if task["instance_id"] == instance_id:
                return task
        return None

    def _write_task(self, dataset_key: str, safe_task: dict[str, Any]) -> Path:
        destination_dir = self.root / dataset_key
        destination_dir.mkdir(parents=True, exist_ok=True)
        destination = destination_dir / f"{safe_task['instance_id']}.json"
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(safe_task, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(destination)
        return destination

    def cache_from_local(self, dataset_key: str, instance_id: str) -> Path:
        task = self.get(instance_id, dataset_key)
        if task is None:
            raise LookupError(f"{instance_id} was not found in the local {dataset_key} dataset")
        return self._write_task(dataset_key, task)

    def cache_dataset(self, dataset_key: str, progress: Callable[..., Any] | None = None) -> dict[str, int]:
        """Validate/count local dataset tasks without network access or copying."""
        tasks = self._local_dataset_tasks(dataset_key)
        total = len(tasks)
        if progress:
            progress(total, total, total)
        return {"total": total, "imported": total}
