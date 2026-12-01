"""S0 workflow runner for one locally cached SWE-bench task.

The runner starts only after the Maintainer receives and validates TaskSpec.
It never executes repository tests on the host. Full SWE-bench verification
remains a separate Docker-harness operation.
"""

from __future__ import annotations

import json
import hashlib
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

from jinja2 import Environment
import yaml

from apf_ajd.llm.client import LocalLLMClient
from apf_ajd.core.experiment_profile import load_experiment_profile
from apf_ajd.core.s0_workflow import execute_s0
from apf_ajd.application.maintainer import MaintainerAgent
from apf_ajd.substrate.ast_tools import create_skeleton
from apf_ajd.substrate.repository import analyze_python_files, build_repository_tree, read_text_file
from apf_ajd.substrate.embedding_retrieval import OllamaEmbeddingClient, retrieve_candidate_files


class WorkflowBlocked(RuntimeError):
    pass


class S0WorkflowRunner:
    def __init__(
        self,
        *,
        project_root: str | Path,
        run_dir: str | Path,
        emit: Callable[[dict[str, Any]], None],
        experiment_profile: dict[str, Any] | None = None,
    ):
        self.project_root = Path(project_root).resolve()
        self.run_dir = Path(run_dir).resolve()
        self.repo_cache_root = Path(os.environ.get(
            "APF_AJD_REPO_CACHE_DIR",
            self.project_root.parent / "shared" / "repo_cache",
        )).expanduser().resolve()
        self.workspace_root = Path(os.environ.get(
            "APF_AJD_WORKSPACES_DIR",
            self.project_root / "workspaces",
        )).expanduser().resolve()
        self._event_sink = emit
        self.current_step_id: str | None = None
        self.active_llm_step: str | None = None
        diagnostics_path = self.run_dir / "llm_diagnostics.json"
        try:
            stored_diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            stored_diagnostics = []
        self.llm_records: list[dict[str, Any]] = stored_diagnostics if isinstance(stored_diagnostics, list) else []
        self.manual_responses_used = 0
        self.emit = self._emit
        self.workflow = yaml.safe_load((self.project_root / "workflow/s0.yaml").read_text(encoding="utf-8"))
        self.experiment_profile = load_experiment_profile(self.project_root, experiment_profile)
        runtime = self.experiment_profile["runtime"]
        embedding = self.experiment_profile["embedding"]
        self.llm = LocalLLMClient(
            model=runtime["model"],
            reasoning_effort=runtime["reasoning_effort"],
            context_length=runtime["context_length"],
            base_url=runtime["base_url"],
            temperature=runtime["temperature"],
            timeout_seconds=runtime["timeout_seconds"],
        )
        self.embedding_client = OllamaEmbeddingClient(
            model=embedding["model"],
            base_url=embedding["base_url"],
            timeout=embedding["timeout_seconds"],
            prefix_mode=embedding["prefix_mode"],
        )
        self.artifacts: dict[str, Any] = {}
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self._write_json("experiment_profile.json", self.experiment_profile)

    def run(self, task_spec: dict[str, Any]) -> dict[str, Any]:
        started = time.time()
        try:
            # The workflow's first transition is delegation to Maintainer.
            # The web entrypoint normally performs this before invoking us;
            # direct CLI callers still enter through the same role boundary.
            if "task_id" in task_spec and "repo_id" in task_spec:
                validated = task_spec
            else:
                validated = MaintainerAgent(self.emit).receive_issue(task_spec)
            self.artifacts["ValidatedTaskSpec"] = validated
            self._write_json("task_spec.json", validated)
            self._write_json("maintainer_interpretation.json", validated.get("maintainer_interpretation", {}))
            self._write_json("localization_assignment.json", {
                "task_id": validated["task_id"],
                "repo_id": validated["repo_id"],
                "base_commit": validated["base_commit"],
                "experiment_profile_id": self.experiment_profile["experiment"]["id"],
                "experiment_profile_sha256": self.experiment_profile["profile_sha256"],
                "protocol_implementation_status": self.experiment_profile["experiment"]["protocol"]["implementation_status"],
                "memory_enabled": False,
                "problem_statement": validated["problem_statement"],
                "request": "결함 원인과 관련된 파일 후보, 심볼, 근거, 신뢰도를 제시한다.",
                "constraints": ["기준 커밋에 존재하는 파일만 제안", "제공된 코드 근거를 인용", "불확실성 명시"],
            })
            outcome = execute_s0(validated, self)
            decision = outcome.decision
            result = {
                "status": decision["status"],
                "decision": decision,
                "task_id": validated["task_id"],
                "base_commit": validated["base_commit"],
                "llm_calls": self._llm_call_count(),
                "manual_responses_used": self._manual_response_count(),
                "experiment_profile_id": self.experiment_profile["experiment"]["id"],
                "experiment_profile_sha256": self.experiment_profile["profile_sha256"],
                "protocol_implementation_status": self.experiment_profile["experiment"]["protocol"]["implementation_status"],
                "memory_enabled": False,
                "duration_seconds": round(time.time() - started, 3),
                "artifacts": sorted(self.artifacts),
            }
            self._write_json("maintainer_decision.json", decision)
            self._write_json("run_result.json", result)
            return result
        except Exception as exc:
            failed_step = self.active_llm_step or self.current_step_id
            recovery_step = self.active_llm_step
            if recovery_step is None and failed_step == "localization.validate":
                recovery_step = "localization.infer"
            elif recovery_step is None and failed_step == "localization.files_infer":
                recovery_step = "localization.files_infer"
            elif recovery_step is None and failed_step in {"patch.gate_and_apply", "developer.self_verify"}:
                recovery_step = "patch.propose"
            elif recovery_step is None and failed_step in {"localization.infer", "patch.propose"}:
                recovery_step = failed_step
            failure = {
                "status": "failed",
                "failed_step_id": failed_step,
                "manual_response_step": recovery_step,
                "error_type": type(exc).__name__,
                "error": str(exc),
                "llm_task": self.active_llm_step,
                "llm_calls": self._llm_call_count(),
                "manual_responses_used": self._manual_response_count(),
                "manual_response_available": recovery_step in {"localization.files_infer", "localization.infer", "patch.propose"},
            }
            self._write_json("failure.json", failure)
            self.emit({
                "step_id": "workflow.failure",
                "agent": "maintainer",
                "status": "failed",
                "failed_step_id": failed_step,
                "manual_response_step": recovery_step,
                "error_type": type(exc).__name__,
                "message": f"{type(exc).__name__}: {exc}",
                "artifact": "failure.json",
            })
            result = {**failure, "reason": f"{type(exc).__name__}: {exc}"}
            self._write_json("run_result.json", result)
            return result

    def _emit(self, event: dict[str, Any]) -> None:
        step_id = event.get("step_id")
        if step_id and step_id != "workflow.failure":
            self.current_step_id = str(step_id)
        self._event_sink(event)

    def _prepare_repository(self, task: dict[str, Any]) -> Path:
        repo_id = str(task["repo_id"]).removesuffix(".git")
        repo_parts = repo_id.split("/")
        task_id = str(task["task_id"])
        base_commit = str(task["base_commit"])
        if len(repo_parts) != 2 or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", part) for part in repo_parts):
            raise ValueError(f"Invalid SWE-bench repository identifier: {repo_id}")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", task_id):
            raise ValueError("Invalid SWE-bench task identifier")
        if not re.fullmatch(r"[0-9a-fA-F]{7,64}", base_commit):
            raise ValueError("Invalid SWE-bench base commit")

        repo_url = f"https://github.com/{repo_id}.git"
        cache_path = self.repo_cache_root / f"{repo_parts[0]}__{repo_parts[1]}.git"
        repo_path = self.workspace_root / task_id / self.run_dir.name / "base"
        repo_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.parent.mkdir(parents=True, exist_ok=True)

        self.emit({
            "step_id": "workspace.prepare",
            "agent": "maintainer",
            "status": "running",
            "message": f"공용 저장소 캐시 확인 후 기준 커밋 작업공간 준비: {repo_id}",
        })
        if not cache_path.exists():
            self._git(["clone", "--quiet", "--filter=blob:none", "--bare", repo_url, str(cache_path)])
        else:
            is_bare = self._git(["rev-parse", "--is-bare-repository"], cwd=cache_path).strip()
            if is_bare != "true":
                raise RuntimeError(f"Repository cache is not a bare Git repository: {cache_path}")

        commit_check = subprocess.run(
            ["git", "cat-file", "-e", f"{base_commit}^{{commit}}"],
            cwd=cache_path, text=True, capture_output=True, timeout=120,
        )
        if commit_check.returncode:
            self.emit({
                "step_id": "workspace.prepare",
                "agent": "maintainer",
                "status": "running",
                "message": "캐시에 없는 기준 커밋을 원격 저장소에서 가져옵니다.",
            })
            try:
                self._git(["fetch", "--quiet", "--filter=blob:none", "origin", base_commit], cwd=cache_path)
            except RuntimeError:
                # Some Git servers reject fetching an unadvertised SHA. Fetch
                # advertised refs, then check whether the requested commit is
                # reachable from one of them.
                self._git(["fetch", "--quiet", "--filter=blob:none", "origin"], cwd=cache_path)
            commit_check = subprocess.run(
                ["git", "cat-file", "-e", f"{base_commit}^{{commit}}"],
                cwd=cache_path, text=True, capture_output=True, timeout=120,
            )
            if commit_check.returncode:
                raise RuntimeError(f"Base commit {base_commit} is unavailable in repository cache {cache_path}")

        if not repo_path.exists():
            self._git([
                "--git-dir", str(cache_path), "worktree", "add", "--quiet",
                "--detach", str(repo_path), base_commit,
            ])
        else:
            common_dir = subprocess.run(
                ["git", "rev-parse", "--git-common-dir"],
                cwd=repo_path, text=True, capture_output=True, timeout=120,
            )
            if common_dir.returncode:
                raise RuntimeError(f"Existing task workspace is not a Git worktree: {repo_path}")
        self._git(["checkout", "--quiet", "--detach", task["base_commit"]], cwd=repo_path)
        self._git(["reset", "--hard", task["base_commit"]], cwd=repo_path)
        self._git(["clean", "-fdx"], cwd=repo_path)
        self._write_json("workspace_manifest.json", {
            "repo_id": repo_id,
            "repo_url": repo_url,
            "repository_cache": str(cache_path),
            "base_commit": base_commit,
            "base_workspace": str(repo_path),
            "developer_workspace": str(repo_path.parent / "developer"),
        })
        self.emit({
            "step_id": "workspace.prepare",
            "agent": "maintainer",
            "status": "completed",
            "message": f"공용 저장소 캐시에서 {task_id} 작업공간을 {base_commit[:12]} 기준으로 준비했습니다.",
            "artifact": "workspace_manifest.json",
        })
        return repo_path

    def _inspect_repository(self, repo: Path, task: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        self.emit({"step_id": "localizer.receive_assignment", "agent": "localizer", "status": "completed", "message": "Maintainer가 전달한 결함 설명과 기준 커밋을 확인했습니다. 후보 파일을 조사합니다."})
        localization_config = self.experiment_profile.get("localization", {})
        file_tree_limit_value = int(localization_config.get("file_tree_max_chars", 0))
        file_tree_limit = file_tree_limit_value if file_tree_limit_value > 0 else None
        file_top_n = int(localization_config.get("file_localization_top_n", 3))
        embedding_top_n = int(localization_config.get("embedding_merge_top_n", 3))

        self.emit({"step_id": "repository.file_tree", "agent": "localizer", "status": "running", "message": "기준 커밋의 Python 파일 계층 트리 생성"})
        file_tree = build_repository_tree(
            repo,
            repo_name=task["repo_id"].split("/")[-1],
            suffixes={".py"},
            max_chars=file_tree_limit,
        )
        file_tree["repo_id"] = task["repo_id"]
        file_tree["base_commit"] = task["base_commit"]
        self._write_json("repository_tree.json", file_tree)
        self.emit({
            "step_id": "repository.file_tree",
            "agent": "localizer",
            "status": "completed",
            "message": f"계층 트리 생성: {file_tree['visible_file_count']}/{file_tree['file_count']}개 Python 파일 표시",
            "artifact": "repository_tree.json",
        })

        file_proposal = self._localize_files(task, file_tree, file_top_n)
        visible_paths = set(file_tree["visible_paths"])
        validated_file_candidates = []
        seen_model_paths: set[str] = set()
        for candidate in sorted(file_proposal["candidates"], key=lambda item: item["rank"]):
            path = candidate["path"]
            if path not in visible_paths:
                raise ValueError(f"File Localizer가 트리에 없는 경로를 제안했습니다: {path}")
            if path in seen_model_paths:
                continue
            seen_model_paths.add(path)
            validated_file_candidates.append(candidate)
            if len(validated_file_candidates) >= file_top_n:
                break
        if not validated_file_candidates:
            raise WorkflowBlocked("파일 트리 기반 국지화에서 후보 파일을 찾지 못했습니다.")
        file_report = {
            "candidates": validated_file_candidates,
            "summary": file_proposal["summary"],
            "uncertainty": file_proposal["uncertainty"],
            "tree_truncated": file_tree["truncated"],
            "tree_visible_file_count": file_tree["visible_file_count"],
            "tree_total_file_count": file_tree["file_count"],
        }
        self._write_json("file_localization_report.json", file_report)

        self.emit({"step_id": "repository.snapshot", "agent": "localizer", "status": "running", "message": "임베딩 검색으로 관련 코드 조각을 검색"})
        cache_root = Path(os.environ.get(
            "APF_AJD_EMBEDDING_CACHE_DIR",
            self.project_root / "data" / "apf_ajd" / "embedding_index",
        )).expanduser().resolve()
        retrieval = retrieve_candidate_files(
            repo,
            repo_id=task["repo_id"],
            base_commit=task["base_commit"],
            issue=task["problem_statement"],
            cache_root=cache_root,
            embedder=self.embedding_client,
            progress=lambda item: self.emit({
                "step_id": "repository.snapshot",
                "agent": "localizer",
                "status": "running",
                "message": item["message"],
            }),
        )
        ranked = retrieval["candidate_files"]
        self._write_json("embedding_retrieval.json", retrieval["report"])

        embedding_top = ranked[:embedding_top_n]
        path_order: list[str] = []
        path_sources: dict[str, dict[str, Any]] = {}
        source_counts: dict[str, int] = {}
        for source_name, candidates in (("file_localization", validated_file_candidates), ("embedding", embedding_top)):
            for candidate in candidates:
                path = candidate["path"]
                if path not in path_sources:
                    path_order.append(path)
                    path_sources[path] = {"path": path}
                path_sources[path][source_name] = candidate
                source_counts[path] = source_counts.get(path, 0) + 1
        ordered_paths = sorted(path_order, key=lambda path: (-source_counts[path], path_order.index(path)))

        contexts = []
        for path in ordered_paths:
            sources = path_sources[path]
            file_hit = sources.get("file_localization", {})
            embedding_hit = sources.get("embedding", {})
            source = read_text_file(repo, path, max_bytes=200_000)
            ast_result = analyze_python_files(repo, [path])[0].to_dict()
            skeleton = create_skeleton(source)[:6000]
            contexts.append({
                "path": path,
                "symbols": [item["qualified_name"] for item in ast_result.get("symbols", [])][:80],
                "code_skeleton": skeleton,
                "file_localization_rank": file_hit.get("rank"),
                "file_localization_reason": file_hit.get("reason"),
                "embedding_rank": embedding_hit.get("rank"),
                "embedding_score": embedding_hit.get("score"),
                "retrieval_evidence": embedding_hit.get("evidence_excerpt"),
            })
        snapshot = {
            "repo_id": task["repo_id"],
            "base_commit": task["base_commit"],
            "candidate_method": "agentless_file_tree_localization_plus_embedding_union",
            "repository_tree_artifact": "repository_tree.json",
            "file_localization_artifact": "file_localization_report.json",
            "embedding_retrieval_artifact": "embedding_retrieval.json",
            "candidate_files": contexts,
        }
        self._write_json("merged_localization_candidates.json", {
            "method": snapshot["candidate_method"],
            "priority_rule": "intersection_first_then_file_localization_order_then_embedding_order",
            "file_localization_candidates": validated_file_candidates,
            "embedding_candidates": embedding_top,
            "merged_candidates": contexts,
        })
        self._write_json("repo_snapshot.json", snapshot)
        self._write_json("localization_context.json", {
            "file_tree": {key: file_tree[key] for key in ("format", "file_count", "visible_file_count", "truncated", "max_chars")},
            "file_localization": file_report,
            "retrieval": retrieval["report"],
            "merged_candidate_count": len(contexts),
            "candidate_files": contexts,
        })
        self.emit({
            "step_id": "localization.candidates.merge",
            "agent": "localizer",
            "status": "completed",
            "message": f"파일 국지화 {len(validated_file_candidates)}개와 전체 저장소 임베딩 상위 {len(embedding_top)}개를 결합해 {len(contexts)}개로 정리했습니다.",
            "artifact": "merged_localization_candidates.json",
        })
        self.emit({
            "step_id": "repository.snapshot",
            "agent": "localizer",
            "status": "completed",
            "message": f"임베딩 인덱스 {'재사용' if retrieval['report']['index_cache_hit'] else '신규 생성'}; 파일 후보 결합 완료",
            "artifact": "repo_snapshot.json",
        })
        return snapshot, contexts

    def _localize_files(self, task: dict[str, Any], file_tree: dict[str, Any], top_n: int) -> dict[str, Any]:
        step = self._step("localization.files_infer")
        request = self._render_request(step["request_template"], {
            "task_id": task["task_id"],
            "issue": {
                "title": task["problem_statement"].splitlines()[0],
                "description": task["problem_statement"],
                "expected_behavior": "",
                "observed_behavior": "",
            },
            "repo_id": task["repo_id"],
            "base_commit": task["base_commit"],
            "source_file_tree": {
                "format": file_tree["format"],
                "tree": file_tree["tree"],
                "truncated": file_tree["truncated"],
                "file_count": file_tree["file_count"],
                "visible_file_count": file_tree["visible_file_count"],
            },
            "maximum_candidates": top_n,
        })
        self._write_json("file_localizer_request.json", request)
        self._write_json("file_localizer_manual_prompt.txt", self._manual_prompt(request, step["response_schema"]))
        self.emit({"step_id": "localization.files_infer", "agent": "localizer", "status": "running", "message": "파일 트리와 이슈를 사용한 Localizer 파일 국지화 (1/1)"})
        response = self._complete_llm_task(
            "localization.files_infer", request, step["response_schema"],
            request_artifact="file_localizer_request.json",
            response_artifact="file_localizer_response.json",
            prompt_artifact="file_localizer_manual_prompt.txt",
        )
        self.emit({"step_id": "localization.files_infer", "agent": "localizer", "status": "completed", "message": f"파일 트리에서 의심 파일 {len(response['candidates'])}개 제안", "artifact": "file_localizer_response.json"})
        return response

    def _localize(self, task: dict[str, Any], snapshot: dict[str, Any], context: list[dict[str, Any]]) -> dict[str, Any]:
        step = self._step("localization.infer")
        request = self._render_request(step["request_template"], {
            "task_id": task["task_id"], "issue": {"title": task["problem_statement"].splitlines()[0], "description": task["problem_statement"], "expected_behavior": "", "observed_behavior": ""},
            "repo_id": task["repo_id"], "base_commit": task["base_commit"], "candidate_files": context, "related_tests": [],
        })
        self._write_json("localizer_request.json", request)
        self._write_json("localizer_manual_prompt.txt", self._manual_prompt(request, step["response_schema"]))
        self.emit({"step_id": "localization.infer", "agent": "localizer", "status": "running", "message": "Localizer LLM task (1/1)"})
        response = self._complete_llm_task(
            "localization.infer", request, step["response_schema"],
            request_artifact="localizer_request.json", response_artifact="localizer_response.json",
            prompt_artifact="localizer_manual_prompt.txt",
        )
        self.emit({"step_id": "localization.infer", "agent": "localizer", "status": "completed", "message": "후보 위치 응답 수신", "artifact": "localizer_response.json"})
        return response

    def _validate_localization(self, proposal: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]:
        self.emit({"step_id": "localization.validate", "agent": "localizer", "status": "running", "message": "Localizer 결과의 경로와 근거 검증"})
        existing = {item["path"]: item for item in snapshot["candidate_files"]}
        candidates = []
        for item in proposal["candidates"]:
            if item["path"] not in existing:
                raise ValueError(f"Localizer가 제공 문맥에 없는 경로를 반환했습니다: {item['path']}")
            supplied_symbols = set(existing[item["path"]].get("symbols", []))
            if item["symbol"] is not None and item["symbol"] not in supplied_symbols:
                raise ValueError(f"Localizer가 코드 골격에 없는 심볼을 반환했습니다: {item['path']}::{item['symbol']}")
            candidates.append(item)
        if not candidates:
            raise WorkflowBlocked("Localizer 후보가 없어 WorkOrder를 만들 수 없습니다.")
        report = {"candidates": candidates, "summary": proposal["summary"], "uncertainty": proposal["uncertainty"]}
        self._write_json("localization_report.json", report)
        self.emit({"step_id": "localization.validate", "agent": "localizer", "status": "completed", "message": f"후보 참조 {len(candidates)}개 확인", "artifact": "localization_report.json"})
        return report

    def _make_work_order(self, task: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]:
        self.emit({"step_id": "work_order.issue", "agent": "maintainer", "status": "running", "message": "검증된 후보 파일을 바탕으로 Developer 작업 범위 설정"})
        paths = list(dict.fromkeys(item["path"] for item in report["candidates"]))[:8]
        work_order = {
            "work_order_id": task["task_id"] + "-work-order",
            "allowed_paths": paths,
            "required_checks": ["git diff --check", "Python AST parse for changed Python files"],
            "prohibited_changes": ["modify paths outside allowed_paths", "execute model-provided shell commands"],
            "integration_test_status": "deferred_to_swebench_docker_harness",
        }
        self._write_json("work_order.json", work_order)
        self.emit({"step_id": "work_order.issue", "agent": "maintainer", "status": "completed", "message": f"Developer 작업 범위 {len(paths)}개 경로로 고정", "artifact": "work_order.json"})
        return work_order

    def _prepare_developer_workspace(self, base_repo: Path, task: dict[str, Any]) -> Path:
        self.emit({"step_id": "developer.workspace.prepare", "agent": "maintainer", "status": "running", "message": "Developer 격리 작업공간 준비"})
        destination = base_repo.parent / "developer"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            self._git(["reset", "--hard", task["base_commit"]], cwd=destination)
            self._git(["clean", "-fdx"], cwd=destination)
        else:
            self._git(["worktree", "add", "--detach", str(destination), task["base_commit"]], cwd=base_repo)
        self.emit({"step_id": "developer.workspace.prepare", "agent": "maintainer", "status": "completed", "message": "기준 커밋에서 격리 Developer workspace 생성"})
        return destination

    def _developer_context(self, repo: Path, task: dict[str, Any], report: dict[str, Any], work_order: dict[str, Any]) -> dict[str, Any]:
        self.emit({"step_id": "developer.context.prepare", "agent": "maintainer", "status": "running", "message": "허용된 파일 범위에서 코드 문맥 구성"})
        code_context = []
        for path in work_order["allowed_paths"]:
            try:
                content = read_text_file(repo, path, max_bytes=200_000)
            except (OSError, ValueError):
                continue
            code_context.append({"path": path, "content": content[:12_000]})
        context = {"code_context": code_context, "test_context": []}
        self._write_json("developer_context.json", context)
        self.emit({"step_id": "developer.context.prepare", "agent": "maintainer", "status": "completed", "message": f"코드 문맥 {len(code_context)}개 파일 구성", "artifact": "developer_context.json"})
        return context

    def _propose_patch(self, task: dict[str, Any], report: dict[str, Any], work_order: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
        step = self._step("patch.propose")
        self.emit({"step_id": "patch.propose", "agent": "developer", "status": "running", "message": "Developer용 LLM 요청 구성 및 패치 제안"})
        request = self._render_request(step["request_template"], {
            "task_id": task["task_id"],
            "issue": {"title": task["problem_statement"].splitlines()[0], "description": task["problem_statement"], "expected_behavior": "", "observed_behavior": ""},
            "work_order": work_order,
            "localization_report": {"candidates": [f"{item['path']}::{item['symbol'] or ''}" for item in report["candidates"]], "evidence_summary": report["summary"]},
            "code_context": context["code_context"], "test_context": context["test_context"],
        })
        self._write_json("developer_request.json", request)
        self._write_json("developer_manual_prompt.txt", self._manual_prompt(request, step["response_schema"]))
        self.emit({"step_id": "patch.propose", "agent": "developer", "status": "running", "message": "Developer LLM task (1/1)"})
        response = self._complete_llm_task(
            "patch.propose", request, step["response_schema"],
            request_artifact="developer_request.json", response_artifact="developer_response.json",
            prompt_artifact="developer_manual_prompt.txt",
        )
        if not response.get("unified_diff", "").strip():
            raise WorkflowBlocked("Developer가 적용할 diff를 제안하지 않았습니다.")
        self.emit({"step_id": "patch.propose", "agent": "developer", "status": "completed", "message": "패치 제안 응답 수신", "artifact": "developer_response.json"})
        return response

    def _apply_patch(self, repo: Path, proposal: dict[str, Any], work_order: dict[str, Any]) -> dict[str, Any]:
        self.emit({"step_id": "patch.gate_and_apply", "agent": "developer", "status": "running", "message": "패치 경로와 적용 가능성 검사"})
        diff = proposal["unified_diff"]
        allowed = set(work_order["allowed_paths"])
        changed = self._diff_paths(diff)
        if not changed:
            raise ValueError("Patch diff에 변경 경로가 없습니다.")
        if not set(changed).issubset(allowed):
            raise ValueError(f"패치가 허용 범위를 벗어났습니다: {sorted(set(changed) - allowed)}")
        diff_path = self.run_dir / "patch.diff"
        diff_path.write_text(diff, encoding="utf-8")
        self._git(["apply", "--check", str(diff_path)], cwd=repo)
        self._git(["apply", str(diff_path)], cwd=repo)
        self._git(["diff", "--check"], cwd=repo)
        self.emit({"step_id": "patch.gate_and_apply", "agent": "developer", "status": "completed", "message": f"허용 범위 내 패치 적용: {len(changed)}개 파일", "artifact": "patch.diff"})
        return {"changed_paths": changed, "diff": diff}

    def _static_verify(self, repo: Path, applied: dict[str, Any]) -> dict[str, Any]:
        self.emit({"step_id": "developer.self_verify", "agent": "developer", "status": "running", "message": "정적 패치 검사 실행"})
        checks = [{"name": "git diff --check", "status": "passed"}]
        for path in applied["changed_paths"]:
            if path.endswith((".py", ".pyi")):
                source = read_text_file(repo, path, max_bytes=200_000)
                parsed = analyze_python_files(repo, [path])[0].parse_result
                if parsed.syntax_error:
                    raise ValueError(f"Python 구문 검사 실패 ({path}): {parsed.syntax_error}")
                checks.append({"name": "Python AST parse", "path": path, "status": "passed"})
        result = {"checks": checks, "integration_tests": "not_run_on_host; use SWE-bench Docker harness"}
        self._write_json("developer_verification.json", result)
        self.emit({"step_id": "developer.self_verify", "agent": "developer", "status": "completed", "message": "정적 검사 완료; 프로젝트 테스트는 호스트에서 실행하지 않음", "artifact": "developer_verification.json"})
        return result

    def _make_submission(self, repo: Path, applied: dict[str, Any], verification: dict[str, Any]) -> dict[str, Any]:
        self.emit({"step_id": "patch.submit", "agent": "developer", "status": "running", "message": "PatchSubmission 산출물 작성"})
        submission = {"changed_paths": applied["changed_paths"], "unified_diff": applied["diff"], "developer_verification": verification}
        self._write_json("patch_submission.json", submission)
        self.emit({"step_id": "patch.submit", "agent": "developer", "status": "completed", "message": "PatchSubmission 생성", "artifact": "patch_submission.json"})
        return submission

    def _maintainer_integration(self, task: dict[str, Any], base_repo: Path, submission: dict[str, Any], work_order: dict[str, Any]) -> dict[str, Any]:
        self.emit({"step_id": "integration.workspace.prepare", "agent": "maintainer", "status": "running", "message": "통합 평가용 기준 커밋 workspace 확인"})
        self.emit({"step_id": "integration.workspace.prepare", "agent": "maintainer", "status": "completed", "message": "기준 저장소 snapshot 확인", "artifact": "repo_snapshot.json"})
        self.emit({"step_id": "integration.verify", "agent": "maintainer", "status": "running", "message": "SWE-bench Docker harness로 패치 통합 평가"})
        report = {
            "task_id": task["task_id"],
            "patch_scope_passed": set(submission["changed_paths"]).issubset(set(work_order["allowed_paths"])),
            "patch_applied": True,
            "static_checks": submission["developer_verification"]["checks"],
        }
        if not report["patch_scope_passed"]:
            report["integration_tests"] = {"status": "not_run", "reason": "패치가 Work Order 허용 경로를 벗어났습니다."}
            self._write_json("integration_report.json", report)
            self.emit({"step_id": "integration.verify", "agent": "maintainer", "status": "completed", "message": "패치 범위 검사를 통과하지 못해 Docker 평가를 생략했습니다.", "artifact": "integration_report.json"})
            return report

        dataset = task.get("dataset")
        if not dataset:
            report["integration_tests"] = {"status": "blocked", "reason": "TaskSpec에 SWE-bench 데이터셋 식별자가 없습니다."}
            self._write_json("integration_report.json", report)
            self.emit({"step_id": "integration.verify", "agent": "maintainer", "status": "blocked", "message": report["integration_tests"]["reason"], "artifact": "integration_report.json"})
            return report

        task_repo_value = os.environ.get("APF_AJD_SWEBENCH_TASK_REPO", "").strip()
        if not task_repo_value or not Path(task_repo_value).expanduser().is_dir():
            reason = (
                "설치된 SWE-bench harness는 task-repo 입력을 요구합니다. "
                "SWE-bench 태스크 저장소를 준비한 뒤 APF_AJD_SWEBENCH_TASK_REPO에 경로를 설정하세요."
            )
            report["integration_tests"] = {"status": "blocked", "reason": reason}
            self._write_json("integration_report.json", report)
            self.emit({"step_id": "integration.verify", "agent": "maintainer", "status": "blocked", "message": reason, "artifact": "integration_report.json"})
            return report
        task_repo = str(Path(task_repo_value).expanduser().resolve())

        eval_dir = self.run_dir / "swebench_eval"
        eval_dir.mkdir(parents=True, exist_ok=True)
        prediction_path = self.run_dir / "swebench_prediction.jsonl"
        prediction = {
            "instance_id": task["task_id"],
            "model_name_or_path": "apf-ajd-s0",
            "model_patch": submission["unified_diff"],
        }
        prediction_path.write_text(json.dumps(prediction, ensure_ascii=False) + "\n", encoding="utf-8")
        harness_run_id = f"apf-s0-{task['task_id']}-{self.run_dir.name}"
        # In SWE-bench v5, --task-repo belongs to the new `swebench eval`
        # CLI. The legacy `python -m swebench.harness.run_evaluation` parser
        # intentionally retains its pre-v5 options and rejects it.
        swebench_cli = Path(sys.executable).with_name("swebench")
        if not swebench_cli.is_file():
            resolved_cli = shutil.which("swebench")
            if resolved_cli:
                swebench_cli = Path(resolved_cli)
        if not swebench_cli.is_file():
            reason = (
                "현재 APF-AJD 가상환경에서 SWE-bench v5 CLI 실행 파일을 찾을 수 없습니다. "
                "같은 환경에 swebench>=5.0.1을 설치한 뒤 다시 시도하세요."
            )
            report["integration_tests"] = {"status": "blocked", "reason": reason}
            self._write_json("integration_report.json", report)
            self.emit({"step_id": "integration.verify", "agent": "maintainer", "status": "blocked", "message": reason, "artifact": "integration_report.json"})
            return report
        command = [
            str(swebench_cli), "eval", str(dataset),
            "--predictions", str(prediction_path),
            "--instance", task["task_id"],
            "--workers", "1",
            "--timeout", "1800",
            "--task-repo", task_repo,
            "--run-id", harness_run_id,
        ]
        stdout_path = self.run_dir / "swebench_harness.stdout.log"
        stderr_path = self.run_dir / "swebench_harness.stderr.log"
        try:
            completed = subprocess.run(
                command,
                cwd=eval_dir,
                capture_output=True,
                text=True,
                timeout=int(os.environ.get("APF_AJD_SWEBENCH_TIMEOUT_SECONDS", "7200")),
                check=False,
            )
            stdout_path.write_text(completed.stdout or "", encoding="utf-8")
            stderr_path.write_text(completed.stderr or "", encoding="utf-8")
            report["harness"] = {
                "command": command,
                "run_id": harness_run_id,
                "exit_code": completed.returncode,
                "stdout_artifact": stdout_path.name,
                "stderr_artifact": stderr_path.name,
            }
            harness_report = self._read_swebench_report(eval_dir, harness_run_id, task["task_id"])
            if completed.returncode != 0 or harness_report is None:
                stderr = completed.stderr or ""
                detail = "\n".join((stderr or "").strip().splitlines()[-8:])
                reason = "SWE-bench 평가가 정상 결과 보고서를 만들지 못했습니다."
                if detail:
                    reason += f" harness 종료 코드: {completed.returncode}. 마지막 오류 내용: {detail}"
                else:
                    reason += " Docker 상태와 harness 로그를 확인하세요."
                report["integration_tests"] = {
                    "status": "blocked",
                    "reason": reason,
                }
                report["harness_report"] = harness_report
                self._write_json("integration_report.json", report)
                self.emit({"step_id": "integration.verify", "agent": "maintainer", "status": "blocked", "message": reason, "artifact": "integration_report.json"})
                return report

            resolved = harness_report.get("resolved") is True
            report["harness_report"] = harness_report
            report["integration_tests"] = {
                "status": "passed" if resolved else "failed",
                "resolved": resolved,
                "reason": "SWE-bench 테스트가 결함 해결을 확인했습니다." if resolved else "SWE-bench 테스트가 패치의 결함 해결을 확인하지 못했습니다.",
            }
            report["harness_report_artifact"] = self._relative_artifact(harness_report.get("_path"))
            self._write_json("integration_report.json", report)
            state = "passed" if resolved else "failed"
            self.emit({"step_id": "integration.verify", "agent": "maintainer", "status": "completed", "message": f"SWE-bench 평가 완료: {state}", "artifact": "integration_report.json"})
            return report
        except FileNotFoundError as exc:
            reason = "현재 APF-AJD 가상환경에서 SWE-bench harness를 찾을 수 없습니다. 같은 가상환경에 swebench를 설치하세요."
            report["integration_tests"] = {"status": "blocked", "reason": reason, "error": str(exc)}
        except subprocess.TimeoutExpired as exc:
            stdout_path.write_text(self._decode_process_output(exc.stdout), encoding="utf-8")
            stderr_path.write_text(self._decode_process_output(exc.stderr), encoding="utf-8")
            report["integration_tests"] = {"status": "blocked", "reason": "SWE-bench 평가 제한 시간을 초과했습니다."}
            report["harness"] = {"run_id": harness_run_id, "stdout_artifact": stdout_path.name, "stderr_artifact": stderr_path.name}
        self._write_json("integration_report.json", report)
        self.emit({"step_id": "integration.verify", "agent": "maintainer", "status": "blocked", "message": report["integration_tests"]["reason"], "artifact": "integration_report.json"})
        return report

    @staticmethod
    def _read_swebench_report(eval_dir: Path, harness_run_id: str, task_id: str) -> dict[str, Any] | None:
        for path in eval_dir.rglob("*.json"):
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            result = payload.get(task_id, payload) if isinstance(payload, dict) else None
            if isinstance(result, dict) and "resolved" in result:
                return {**result, "_path": str(path)}
        return None

    def _relative_artifact(self, path: str | None) -> str | None:
        if not path:
            return None
        try:
            return Path(path).resolve().relative_to(self.run_dir).as_posix()
        except ValueError:
            return path

    @staticmethod
    def _decode_process_output(value: str | bytes | None) -> str:
        if value is None:
            return ""
        return value.decode("utf-8", errors="replace") if isinstance(value, bytes) else value

    def _decision(self, integration: dict[str, Any]) -> dict[str, Any]:
        integration_status = integration.get("integration_tests", {}).get("status")
        static_passed = all(item.get("status") == "passed" for item in integration.get("static_checks", []))
        if not integration.get("patch_scope_passed") or not static_passed or integration_status == "failed":
            status = "rejected"
            reason = "패치 범위, 정적 검사 또는 SWE-bench 통합 테스트가 수락 조건을 충족하지 못했습니다."
        elif integration_status == "passed":
            status = "accepted"
            reason = "패치 범위, 정적 검사, SWE-bench 통합 테스트가 모두 통과했습니다."
        else:
            status = "blocked"
            reason = integration.get("integration_tests", {}).get("reason", "통합 테스트 결과가 없어 판정을 보류합니다.")
        decision = {
            "status": status,
            "accepted": status == "accepted",
            "reason": reason,
            "evidence": "integration_report.json",
        }
        self.emit({"step_id": "maintainer.decide", "agent": "maintainer", "status": status, "message": decision["reason"], "artifact": "maintainer_decision.json"})
        return decision

    def _step(self, step_id: str) -> dict[str, Any]:
        for step in self.workflow.get("steps", []):
            if step.get("id") == step_id:
                return step
        raise KeyError(f"Workflow step is missing: {step_id}")

    def _complete_llm_task(
        self,
        step_id: str,
        request: dict[str, Any],
        schema_relative: str,
        *,
        request_artifact: str,
        response_artifact: str,
        prompt_artifact: str,
    ) -> dict[str, Any]:
        self.active_llm_step = step_id
        manual_path = self.run_dir / "manual_responses" / f"{step_id}.json"
        replay_path, replay_key = self._replay_cache_location(step_id, request, schema_relative)
        replay_enabled = self.experiment_profile["cache"]["cross_run_llm_replay"]
        record: dict[str, Any] = {
            "step_id": step_id,
            "model": self.llm.model,
            "reasoning_effort": self.llm.reasoning_effort,
            "context_length": self.llm.context_length,
            "temperature": self.llm.temperature,
            "cross_run_replay_enabled": replay_enabled,
            "request_artifact": request_artifact,
            "prompt_artifact": prompt_artifact,
            "response_artifact": response_artifact,
            "schema": schema_relative,
            "replay_cache_key": replay_key,
        }
        try:
            if manual_path.is_file():
                response = json.loads(manual_path.read_text(encoding="utf-8"))
                if not isinstance(response, dict):
                    raise ValueError("붙여 넣은 LLM 응답은 JSON 객체여야 합니다.")
                record.update({"provider": "manual_paste", "status": "response_received", "manual_response_artifact": manual_path.relative_to(self.run_dir).as_posix()})
                self.manual_responses_used += 1
            elif self._has_validated_prior_response(step_id, response_artifact):
                response = json.loads((self.run_dir / response_artifact).read_text(encoding="utf-8"))
                record.update({"provider": "cached_prior_response", "status": "response_reused"})
            elif replay_enabled and (cached_response := self._read_replay_cache(replay_path, schema_relative)) is not None:
                response = cached_response
                record.update({"provider": "replay_cache", "status": "response_reused"})
            else:
                schema = json.loads((self.project_root / schema_relative).read_text(encoding="utf-8"))
                if self.experiment_profile["runtime"].get("provider") == "mock_fixture":
                    response = self._mock_llm_response(step_id, request)
                    record.update({"provider": "mock_fixture", "status": "response_received", "mock": True})
                else:
                    record.update({"provider": "local_ollama", "status": "requesting"})
                    response = self.llm.complete(request, response_schema=schema)
                    record.update({"provider": "local_ollama", "status": "response_received"})
                    if self.llm.last_call:
                        record["local_runtime"] = self.llm.last_call
            self._write_json(response_artifact, response)
            self._validate_schema(schema_relative, response)
            record["status"] = "schema_validated"
            if replay_enabled:
                self._write_replay_cache(replay_path, response)
            self.llm_records.append(record)
            self._write_json("llm_diagnostics.json", self.llm_records)
            self.active_llm_step = None
            return response
        except Exception as exc:
            record.update({"status": "failed", "error_type": type(exc).__name__, "error": str(exc)})
            if self.llm.last_call and record.get("provider") == "local_ollama":
                record["local_runtime"] = self.llm.last_call
            self.llm_records.append(record)
            self._write_json("llm_diagnostics.json", self.llm_records)
            raise

    def _mock_llm_response(self, step_id: str, request: dict[str, Any]) -> dict[str, Any]:
        """Return deterministic placeholder outputs; never claim a repair succeeded."""
        if step_id == "localization.files_infer":
            tree = request["input"]["repository"]["source_file_tree"]["tree"]
            paths = self._paths_from_tree(tree)
            issue_text = request["input"]["issue"].get("description", "").lower()
            issue_terms = {
                token for token in re.findall(r"[a-z_][a-z0-9_]{2,}", issue_text)
                if token not in {"the", "and", "for", "with", "when", "that", "this", "from", "should"}
            }
            paths.sort(key=lambda path: (
                -sum(1 for token in issue_terms if token in path.lower()),
                path,
            ))
            count = int(request["input"]["repository"]["maximum_candidates"])
            return {
                "candidates": [
                    {"path": path, "rank": index, "reason": "Mock fixture lexical path match; not an LLM judgment."}
                    for index, path in enumerate(paths[:count], start=1)
                ],
                "summary": "Mock fixture ranks the complete source tree by issue-word overlap with file paths.",
                "uncertainty": "Synthetic lexical result; no code semantics or LLM inference was used.",
            }
        if step_id == "localization.infer":
            files = request["input"]["repository"]["merged_candidate_files"]
            candidates = []
            for rank, item in enumerate(files[:3], start=1):
                symbols = item.get("symbols", [])
                symbol = symbols[0] if symbols else None
                candidates.append({
                    "path": item["path"], "symbol": symbol, "rank": rank,
                    "reason": "Mock fixture: selected first supplied candidate.",
                    "evidence": [{
                        "source": "symbol" if symbol else "excerpt",
                        "reference": symbol or item["path"],
                        "observation": "Synthetic placeholder; no semantic analysis was performed.",
                    }],
                })
            return {"candidates": candidates, "summary": "Mock symbol localization placeholder.", "uncertainty": "Synthetic result; not suitable for repair decisions."}
        if step_id == "patch.propose":
            return {
                "root_cause_hypothesis": "Mock fixture does not analyze the defect.",
                "unified_diff": "",
                "regression_test_rationale": "No test was generated by the placeholder provider.",
                "uncertainty": "Synthetic response only; no patch is proposed.",
            }
        raise ValueError(f"No mock LLM fixture for workflow step: {step_id}")

    @staticmethod
    def _paths_from_tree(tree: str) -> list[str]:
        """Decode file paths from the indented tree representation."""
        lines = tree.splitlines()
        if not lines:
            return []
        root = lines[0].strip().rstrip("/")
        stack: list[tuple[int, str]] = [(-1, root)]
        paths = []
        for line in lines[1:]:
            if "[tree truncated:" in line:
                continue
            indent = len(line) - len(line.lstrip(" "))
            value = line.strip()
            while stack and stack[-1][0] >= indent:
                stack.pop()
            if value.endswith("/"):
                stack.append((indent, value.rstrip("/")))
            else:
                parts = [part for _, part in stack[1:]] + [value]
                paths.append("/".join(parts))
        return paths

    def _replay_cache_location(
        self, step_id: str, request: dict[str, Any], schema_relative: str
    ) -> tuple[Path, str]:
        """Return a stable cache path for the same task, prompt inputs, model, and schema."""
        schema = json.loads((self.project_root / schema_relative).read_text(encoding="utf-8"))
        cache_identity = {
            "step_id": step_id,
            "model": self.llm.model,
            "reasoning_effort": self.llm.reasoning_effort,
            "request": request,
            "schema": schema,
        }
        serialized = json.dumps(cache_identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        key = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        cache_root = Path(os.environ.get(
            "APF_AJD_LLM_REPLAY_DIR",
            self.project_root / "data" / "apf_ajd" / "llm_replay",
        )).expanduser().resolve()
        return cache_root / f"{key}.json", key

    @staticmethod
    def _write_replay_cache(path: Path, response: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(f".{os.getpid()}.tmp")
        temporary.write_text(json.dumps(response, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        temporary.replace(path)

    def _read_replay_cache(self, path: Path, schema_relative: str) -> dict[str, Any] | None:
        try:
            response = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(response, dict):
                return None
            self._validate_schema(schema_relative, response)
            return response
        except Exception:
            # A damaged or stale cache entry must not prevent a fresh LLM call.
            return None

    def _has_validated_prior_response(self, step_id: str, response_artifact: str) -> bool:
        return (self.run_dir / response_artifact).is_file() and any(
            item.get("step_id") == step_id and item.get("status") == "schema_validated"
            for item in self.llm_records
        )

    def _llm_call_count(self) -> int:
        return sum(item.get("provider") == "local_ollama" for item in self.llm_records)

    def _manual_response_count(self) -> int:
        return sum(item.get("provider") == "manual_paste" for item in self.llm_records)

    def _manual_prompt(self, request: dict[str, Any], schema_relative: str) -> str:
        schema = json.loads((self.project_root / schema_relative).read_text(encoding="utf-8"))
        return "\n\n".join([
            "역할: 결함 수리 작업의 지정된 LLM 태스크를 수행한다.",
            "지침: 입력의 constraints를 지킨다. 아래 JSON Schema에 맞는 JSON 객체를 ```json 코드 블록 안에 출력한다. 블록 밖에는 설명을 쓰지 않는다. 사용자는 채팅 UI의 코드 복사 버튼으로 블록 내용만 복사한다.",
            "요청 JSON:\n" + json.dumps(request, ensure_ascii=False, indent=2),
            "응답 JSON Schema:\n" + json.dumps(schema, ensure_ascii=False, indent=2),
        ])

    def submit_manual_response(self, step_id: str, response_text: str) -> Path:
        if step_id not in {"localization.files_infer", "localization.infer", "patch.propose"}:
            raise ValueError("수동 응답을 받을 수 없는 LLM 단계입니다.")
        response = self._parse_manual_json(response_text)
        if not isinstance(response, dict):
            raise ValueError("LLM 응답은 JSON 객체여야 합니다.")
        destination = self.run_dir / "manual_responses" / f"{step_id}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(response, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        return destination

    @staticmethod
    def _parse_manual_json(response_text: str) -> dict[str, Any]:
        """Accept raw JSON or a single Markdown JSON fence from chat UIs."""
        text = response_text.strip()
        fenced = re.fullmatch(r"```(?:json)?\s*\n?(.*?)\n?```", text, flags=re.IGNORECASE | re.DOTALL)
        if fenced:
            text = fenced.group(1).strip()
        response = json.loads(text)
        if not isinstance(response, dict):
            raise ValueError("LLM 응답은 JSON 객체여야 합니다.")
        return response

    def _render_request(self, template_relative: str, context: dict[str, Any]) -> dict[str, Any]:
        env = Environment(autoescape=False)
        template = env.from_string((self.project_root / template_relative).read_text(encoding="utf-8"))
        return json.loads(template.render(**context))

    def _validate_schema(self, schema_relative: str, payload: dict[str, Any]) -> None:
        try:
            from jsonschema import validate
        except ImportError as exc:
            raise RuntimeError("Install S0 dependencies from requirements-s0.txt") from exc
        schema = json.loads((self.project_root / schema_relative).read_text(encoding="utf-8"))
        validate(instance=payload, schema=schema)

    @staticmethod
    def _diff_paths(diff: str) -> list[str]:
        paths = []
        for line in diff.splitlines():
            if not line.startswith("diff --git "):
                continue
            parts = line.split()
            if len(parts) != 4:
                raise ValueError("Malformed diff header")
            raw = parts[3][2:]
            path = Path(raw)
            if path.is_absolute() or ".." in path.parts or raw.startswith("/"):
                raise ValueError("Diff contains an absolute or traversing path")
            paths.append(path.as_posix())
        return list(dict.fromkeys(paths))

    def _git(self, args: list[str], *, cwd: Path | None = None) -> str:
        completed = subprocess.run(["git", *args], cwd=cwd, text=True, capture_output=True, timeout=900)
        if completed.returncode:
            raise RuntimeError(f"git {' '.join(args[:2])} failed: {completed.stderr[-4000:]}")
        return completed.stdout

    def _write_json(self, filename: str, value: Any) -> None:
        self.artifacts[filename] = value
        path = self.run_dir / filename
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
