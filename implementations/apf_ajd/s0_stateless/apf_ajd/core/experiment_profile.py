"""Load and fingerprint an experiment condition profile."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml


DEFAULT_PROFILE = Path("specs/experiments/apf_ajd_3a_stateless.yaml")


def load_experiment_profile(
    project_root: str | Path,
    profile_snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    root = Path(project_root).resolve()
    path = root / DEFAULT_PROFILE
    profile = dict(profile_snapshot) if profile_snapshot else yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(profile, dict):
        raise ValueError(f"Experiment profile must be a YAML mapping: {path}")
    profile.pop("profile_path", None)
    profile.pop("profile_sha256", None)
    experiment = profile.get("experiment", {})
    benchmark = profile.get("benchmark", {})
    runtime = profile.get("runtime", {})
    memory = profile.get("memory", {})
    if not experiment.get("id") or not experiment.get("revision"):
        raise ValueError("Experiment profile requires experiment.id and experiment.revision")
    if benchmark.get("dataset_key") != "lite":
        raise ValueError("The stateless baseline profile is currently pinned to SWE-bench Lite")
    provider = runtime.get("provider")
    if provider not in {"mock_fixture", "ollama_native_chat"}:
        raise ValueError(f"Unsupported LLM provider: {provider}")
    if not runtime.get("model") or runtime.get("context_length") != 8192:
        raise ValueError("Baseline profile must pin a model and an 8192-token context")
    if provider == "ollama_native_chat" and runtime.get("reasoning_effort") != "high":
        raise ValueError("Ollama profile must pin reasoning effort to high")
    if memory.get("cross_task_memory_enabled") is not False:
        raise ValueError("Stateless baseline must disable cross-task memory")
    if memory.get("episodic", {}).get("enabled_for_retrieval") is not False:
        raise ValueError("Stateless baseline may record episodes but must not retrieve them")
    if memory.get("semantic", {}).get("retrieval_enabled") is not False:
        raise ValueError("Stateless baseline must disable semantic-memory retrieval")
    if memory.get("procedural", {}).get("retrieval_enabled") is not False:
        raise ValueError("Stateless baseline must disable procedural-memory retrieval")
    if profile.get("cache", {}).get("cross_run_llm_replay") is not False:
        raise ValueError("Stateless baseline must disable cross-run LLM replay")
    canonical = json.dumps(profile, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return {
        **profile,
        "profile_path": DEFAULT_PROFILE.as_posix(),
        "profile_sha256": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
    }


def run_metadata(profile: dict[str, Any]) -> dict[str, Any]:
    runtime = profile["runtime"]
    experiment = profile["experiment"]
    memory = profile["memory"]
    return {
        "experiment_profile_id": experiment["id"],
        "experiment_profile_revision": experiment["revision"],
        "experiment_profile_sha256": profile["profile_sha256"],
        "protocol_implementation_status": experiment["protocol"]["implementation_status"],
        "llm_model": runtime["model"],
        "reasoning_effort": runtime["reasoning_effort"],
        "context_length": runtime["context_length"],
        "memory_enabled": memory["cross_task_memory_enabled"],
    }
