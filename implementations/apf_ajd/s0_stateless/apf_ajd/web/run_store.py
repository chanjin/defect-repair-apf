"""Read run records and step events written by the S0 runtime."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import uuid


class RunStore:
    def __init__(self, root: str | Path, state_root: str | Path | None = None):
        self.root = Path(root).resolve()
        self.state_root = Path(state_root).resolve() if state_root else self.root.parent / "task_state"

    def create_run(self, task: dict[str, Any], metadata: dict[str, Any] | None = None) -> tuple[str, Path]:
        self.root.mkdir(parents=True, exist_ok=True)
        run_id = uuid.uuid4().hex[:12]
        run_dir = self.root / run_id
        run_dir.mkdir()
        record = {
            "run_id": run_id,
            "task_id": task.get("instance_id"),
            "dataset": task.get("dataset"),
            "base_commit": task.get("base_commit"),
            "status": "queued",
            "decision": "대기",
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        if metadata:
            record.update(metadata)
        self._write_record(run_dir, record)
        return run_id, run_dir

    def emit(self, run_id: str, event: dict[str, Any]) -> None:
        run_dir = self._run_dir(run_id)
        run_dir.mkdir(parents=True, exist_ok=True)
        event = {**event, "timestamp": datetime.now(timezone.utc).isoformat()}
        with (run_dir / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        record_path = run_dir / "run.json"
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            record = {"run_id": run_id}
        record["current_step"] = event.get("failed_step_id") or event.get("step_id")
        record["current_step_status"] = event.get("status")
        record["current_message"] = event.get("message", "")
        if event.get("failed_step_id"):
            record["failed_step_id"] = event["failed_step_id"]
        if event.get("error_type"):
            record["error_type"] = event["error_type"]
        self._write_record(run_dir, record)
        task_id = record.get("task_id")
        if isinstance(task_id, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", task_id):
            self._update_task_state(task_id, run_id, record, event)

    def update_run(self, run_id: str, **updates: Any) -> None:
        run_dir = self._run_dir(run_id)
        path = run_dir / "run.json"
        record = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {"run_id": run_id}
        record.update(updates)
        self._write_record(run_dir, record)
        task_id = record.get("task_id")
        if isinstance(task_id, str) and re.fullmatch(r"[A-Za-z0-9_.-]+", task_id):
            self._update_task_state(task_id, run_id, record, None)

    def get_task_state(self, task_id: str) -> dict[str, Any] | None:
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", task_id):
            raise ValueError("Invalid task id")
        path = self.state_root / f"{task_id}.json"
        if not path.is_file() or path.is_symlink():
            return None
        try:
            state = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        return state if isinstance(state, dict) else None

    def _update_task_state(
        self, task_id: str, run_id: str, run: dict[str, Any], event: dict[str, Any] | None
    ) -> None:
        self.state_root.mkdir(parents=True, exist_ok=True)
        state_path = self.state_root / f"{task_id}.json"
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            state = {"schema_version": "1.0", "task_id": task_id, "runs": []}
        runs = state.setdefault("runs", [])
        run_state = next((item for item in runs if item.get("run_id") == run_id), None)
        if run_state is None:
            run_state = {"run_id": run_id, "events": []}
            runs.append(run_state)
        run_state.update({key: run[key] for key in (
            "status", "decision", "created_at", "finished_at", "llm_calls",
            "failed_step_id", "manual_response_step", "error_type", "error_detail",
            "experiment_profile_id", "experiment_profile_revision", "experiment_profile_sha256",
            "protocol_implementation_status", "llm_model", "reasoning_effort", "context_length", "memory_enabled",
        ) if key in run})
        run_state["dataset"] = run.get("dataset")
        run_state["base_commit"] = run.get("base_commit")
        run_state["artifacts"] = self._list_artifacts(self.root / run_id)
        run_state["updated_at"] = datetime.now(timezone.utc).isoformat()
        if event is not None:
            run_state.setdefault("events", []).append(event)
            run_state["current_step"] = event.get("failed_step_id") or event.get("step_id")
            run_state["current_step_status"] = event.get("status")
            run_state["current_message"] = event.get("message", "")
            if event.get("failed_step_id"):
                run_state["failed_step_id"] = event["failed_step_id"]
            if event.get("manual_response_step"):
                run_state["manual_response_step"] = event["manual_response_step"]
            if event.get("error_type"):
                run_state["error_type"] = event["error_type"]
            if event.get("message") and event.get("status") == "failed":
                run_state["error_detail"] = event["message"]
        state.update({
            "task_id": task_id,
            "current_run_id": run_id,
            "current_status": run_state.get("status", "running"),
            "current_step": run_state.get("current_step"),
            "current_step_status": run_state.get("current_step_status"),
            "current_message": run_state.get("current_message", ""),
            "current_error": run_state.get("error_detail"),
            "failed_step_id": run_state.get("failed_step_id"),
            "manual_response_step": run_state.get("manual_response_step"),
            "updated_at": run_state["updated_at"],
        })
        temporary = state_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(state_path)

    @staticmethod
    def _write_record(run_dir: Path, record: dict[str, Any]) -> None:
        temporary = run_dir / "run.json.tmp"
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(run_dir / "run.json")

    def list_runs(self) -> list[dict[str, Any]]:
        records: list[dict[str, Any]] = []
        if not self.root.exists():
            return records
        for record_path in self.root.glob("*/run.json"):
            try:
                record = json.loads(record_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(record, dict):
                record.setdefault("run_id", record_path.parent.name)
                records.append(record)
        return sorted(records, key=lambda item: str(item.get("created_at", "")), reverse=True)

    def get_run(self, run_id: str) -> dict[str, Any] | None:
        run_dir = self._run_dir(run_id)
        record_path = run_dir / "run.json"
        if not record_path.is_file():
            return None
        try:
            record = json.loads(record_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not isinstance(record, dict):
            return None
        record.setdefault("run_id", run_id)
        record["events"] = self._read_events(run_dir / "events.jsonl")
        record["artifacts"] = self._list_artifacts(run_dir)
        return record

    def read_artifact(self, run_id: str, relative_path: str, *, max_bytes: int = 500_000) -> str:
        run_dir = self._run_dir(run_id)
        relative = Path(relative_path)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError("Artifact path must be relative to its run directory")
        path = run_dir / relative
        resolved = path.resolve(strict=True)
        if run_dir not in resolved.parents or path.is_symlink() or not resolved.is_file():
            raise ValueError("Invalid artifact path")
        if resolved.stat().st_size > max_bytes:
            raise ValueError("Artifact is too large to display")
        return resolved.read_text(encoding="utf-8", errors="replace")

    def _run_dir(self, run_id: str) -> Path:
        if not run_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for char in run_id):
            raise ValueError("Invalid run id")
        return self.root / run_id

    @staticmethod
    def _read_events(path: Path) -> list[dict[str, Any]]:
        if not path.is_file():
            return []
        events: list[dict[str, Any]] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                events.append(item)
        return events

    @staticmethod
    def _list_artifacts(run_dir: Path) -> list[str]:
        if not run_dir.is_dir():
            return []
        artifacts = []
        for path in run_dir.rglob("*"):
            relative = path.relative_to(run_dir)
            if (
                path.is_file()
                and not path.is_symlink()
                and path.name not in {"run.json", "events.jsonl"}
                and relative.parts[0] != "workspace"
            ):
                artifacts.append(relative.as_posix())
        return sorted(artifacts)
