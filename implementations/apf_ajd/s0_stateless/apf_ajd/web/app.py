"""Local dashboard for cached SWE-bench tasks and S0 workflow execution."""

from __future__ import annotations

import os
import json
import threading
import uuid
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
import yaml

from .run_store import RunStore
from .batch_store import BatchStore
from apf_ajd.application.maintainer import MaintainerAgent
from apf_ajd.application.task_store import DATASETS, LocalTaskStore
from apf_ajd.core.s0_runner import S0WorkflowRunner
from apf_ajd.core.experiment_profile import load_experiment_profile, run_metadata


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TEMPLATE_ROOT = Path(__file__).parent / "templates"
RUN_ROOT = Path(os.environ.get("APF_AJD_RUNS_DIR", PROJECT_ROOT / "runs"))
TASK_ROOT = Path(os.environ.get("APF_AJD_TASKS_DIR", PROJECT_ROOT / "data" / "swebench" / "tasks"))
SHARED_DATASET_ROOT = Path(os.environ.get(
    "APF_AJD_LITE_DATASET_PATH",
    PROJECT_ROOT.parent / "shared" / "datasets" / "swebench_lite",
))
TASK_STATE_ROOT = Path(os.environ.get("APF_AJD_TASK_STATE_DIR", PROJECT_ROOT / "data" / "swebench" / "task_state"))

app = FastAPI(title="APF-AJD S0", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=Path(__file__).parent / "static"), name="static")
templates = Jinja2Templates(directory=TEMPLATE_ROOT)
run_store = RunStore(RUN_ROOT, TASK_STATE_ROOT)
batch_store = BatchStore(RUN_ROOT / "batches")
task_store = LocalTaskStore(TASK_ROOT, dataset_root=SHARED_DATASET_ROOT)
EXPERIMENT_PROFILE = load_experiment_profile(PROJECT_ROOT)
CACHE_JOBS: dict[str, dict[str, Any]] = {}
CACHE_JOBS_LOCK = threading.Lock()


def _validate_profile_overrides(payload: dict[str, Any]) -> None:
    runtime = EXPERIMENT_PROFILE["runtime"]
    if payload.get("llm_model") and payload["llm_model"] != runtime["model"]:
        raise HTTPException(status_code=422, detail="실험 프로파일에 고정된 모델과 요청 모델이 다릅니다. 프로파일을 복사해 별도 조건으로 관리하세요.")
    if payload.get("reasoning_effort") and payload["reasoning_effort"] != runtime["reasoning_effort"]:
        raise HTTPException(status_code=422, detail="실험 프로파일에 고정된 추론 강도와 요청 설정이 다릅니다.")


def _validate_profile_dataset(dataset_key: str | None) -> str:
    pinned = EXPERIMENT_PROFILE["benchmark"]["dataset_key"]
    if dataset_key is not None and dataset_key != pinned:
        raise HTTPException(status_code=422, detail=f"이 실험 프로파일은 SWE-bench {pinned} 데이터셋으로 고정되어 있습니다.")
    return pinned


@lru_cache(maxsize=1)
def _workflow_steps() -> list[dict[str, Any]]:
    workflow_path = PROJECT_ROOT / "workflow" / "s0.yaml"
    if not workflow_path.is_file():
        return []
    definition = yaml.safe_load(workflow_path.read_text(encoding="utf-8")) or {}
    return definition.get("steps", [])


def _workflow_progress(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    latest: dict[str, dict[str, Any]] = {}
    failed_step = None
    for event in events:
        step_id = event.get("step_id")
        if step_id == "workflow.failure":
            failed_step = event.get("failed_step_id")
        elif step_id:
            if event.get("agent") == "operator" and event.get("resume_failed_step"):
                latest[event["resume_failed_step"]] = {
                    "status": "pending",
                    "message": "수동 응답을 받아 재시작 대기",
                }
                target_step = event.get("resume_target_step")
                if target_step:
                    latest[target_step] = {
                        "status": "pending",
                        "message": "수동 응답을 사용해 재실행 대기",
                    }
                failed_step = None
            latest[step_id] = event
    progress = []
    for definition in _workflow_steps():
        step_id = definition.get("id")
        event = latest.get(step_id, {})
        status = event.get("status", "pending")
        if step_id == failed_step:
            status = "failed"
        progress.append({
            "id": step_id,
            "agent": definition.get("agent", ""),
            "kind": definition.get("kind", ""),
            "task_type": definition.get("task_type"),
            "status": status,
            "message": event.get("message", ""),
        })
    return progress


@app.get("/", response_class=HTMLResponse)
def index(request: Request):
    selected_dataset = EXPERIMENT_PROFILE["benchmark"]["dataset_key"]
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "tasks": task_store.list_tasks(selected_dataset),
            "datasets": DATASETS,
            "selected_dataset": selected_dataset,
            "task_root": str(TASK_ROOT),
            "dataset_root": str(SHARED_DATASET_ROOT),
            "task_states": {state.get("task_id"): state for task in task_store.list_tasks(selected_dataset) if (state := run_store.get_task_state(task["instance_id"]))},
            "steps": _workflow_steps(),
            "runs": run_store.list_runs(),
            "runner_ready": False,
            "experiment_profile": EXPERIMENT_PROFILE,
        },
    )


@app.get("/batch", response_class=HTMLResponse)
def batch_page(request: Request):
    selected_dataset = EXPERIMENT_PROFILE["benchmark"]["dataset_key"]
    return templates.TemplateResponse(
        request=request,
        name="batch.html",
        context={
            "tasks": task_store.list_tasks(),
            "batches": batch_store.list(),
            "experiment_profile": EXPERIMENT_PROFILE,
            "datasets": DATASETS,
            "selected_dataset": selected_dataset,
            "dataset_root": str(SHARED_DATASET_ROOT),
        },
    )


@app.get("/api/tasks")
def cached_tasks(dataset: str | None = None):
    if dataset is not None and dataset not in DATASETS:
        raise HTTPException(status_code=400, detail="dataset must be lite, verified, or full")
    return {
        "task_dir": str(TASK_ROOT),
        "dataset_path": str(SHARED_DATASET_ROOT),
        "dataset": dataset,
        "tasks": task_store.list_tasks(dataset),
    }


def _cache_dataset_job(job_id: str, dataset_key: str) -> None:
    with CACHE_JOBS_LOCK:
        CACHE_JOBS[job_id].update({"status": "running", "started_at": datetime.now(timezone.utc).isoformat()})
    try:
        result = task_store.cache_dataset(
            dataset_key,
            progress=lambda current, total, imported: _update_cache_job(job_id, current=current, total=total, imported=imported),
        )
        with CACHE_JOBS_LOCK:
            CACHE_JOBS[job_id].update({"status": "completed", **result, "finished_at": datetime.now(timezone.utc).isoformat()})
    except Exception as exc:
        with CACHE_JOBS_LOCK:
            CACHE_JOBS[job_id].update({"status": "failed", "error": f"{type(exc).__name__}: {exc}", "finished_at": datetime.now(timezone.utc).isoformat()})


def _update_cache_job(job_id: str, **updates: Any) -> None:
    with CACHE_JOBS_LOCK:
        if job_id in CACHE_JOBS:
            CACHE_JOBS[job_id].update(updates)


@app.post("/api/tasks/cache-dataset", status_code=202)
def cache_dataset(payload: dict[str, Any]):
    dataset_key = payload.get("dataset")
    if dataset_key not in DATASETS:
        raise HTTPException(status_code=422, detail="dataset must be lite, verified, or full")
    _validate_profile_dataset(dataset_key)
    job_id = uuid.uuid4().hex[:12]
    with CACHE_JOBS_LOCK:
        CACHE_JOBS[job_id] = {"job_id": job_id, "dataset": dataset_key, "status": "queued", "current": 0, "total": None, "imported": 0}
    threading.Thread(target=_cache_dataset_job, args=(job_id, dataset_key), daemon=True).start()
    return {"job_id": job_id, "status": "queued"}


@app.get("/api/tasks/cache-jobs/{job_id}")
def cache_job_status(job_id: str):
    with CACHE_JOBS_LOCK:
        job = CACHE_JOBS.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Cache job not found")
        return dict(job)


@app.get("/api/tasks/{instance_id}")
def task_details(instance_id: str, dataset: str | None = None):
    if dataset is not None and dataset not in DATASETS:
        raise HTTPException(status_code=400, detail="dataset must be lite, verified, or full")
    try:
        task = task_store.get(instance_id, dataset)
        if task is None:
            raise HTTPException(status_code=404, detail="로컬 캐시에 태스크가 없습니다. 먼저 CLI로 가져오세요.")
        return {**task, "processing_state": run_store.get_task_state(instance_id)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


def _execute_run(
    run_id: str,
    run_dir: Path,
    validated_task: dict[str, Any],
    *,
    resuming: bool = False,
    experiment_profile: dict[str, Any] | None = None,
) -> None:
    run_store.update_run(run_id, status="running", decision="실행 중")
    if resuming:
        run_store.emit(run_id, {
            "step_id": "workspace.prepare",
            "agent": "maintainer",
            "status": "running",
            "message": "수동 LLM 응답을 보존하고 기준 커밋부터 결정론 단계를 재구성합니다.",
        })
    try:
        runner = S0WorkflowRunner(
            project_root=PROJECT_ROOT,
            run_dir=run_dir,
            emit=lambda event: run_store.emit(run_id, event),
            experiment_profile=experiment_profile,
        )
        result = runner.run(validated_task)
    except Exception as exc:
        result = {"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "error_type": type(exc).__name__, "error": str(exc)}
        run_store.emit(run_id, {"step_id": "workflow.failure", "agent": "maintainer", "status": "failed", "failed_step_id": "runner.startup", "error_type": type(exc).__name__, "message": result["reason"]})
    run_store.update_run(
        run_id,
        status=result.get("status", "failed"),
        decision=(result.get("decision") or {}).get("reason", result.get("reason", "실행 종료")),
        finished_at=datetime.now(timezone.utc).isoformat(),
        llm_calls=result.get("llm_calls"),
        failed_step_id=result.get("failed_step_id"),
        manual_response_step=result.get("manual_response_step"),
        error_type=result.get("error_type"),
        error_detail=result.get("error", result.get("reason")),
        manual_response_available=result.get("manual_response_available", False),
    )


@app.post("/api/runs", status_code=202)
def start_run(payload: dict[str, Any]):
    task_id = payload.get("task_id", "")
    dataset_key = _validate_profile_dataset(payload.get("dataset"))
    try:
        task = task_store.get(task_id, dataset_key)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if task is None:
        raise HTTPException(status_code=404, detail="선택한 태스크가 로컬 캐시에 없습니다.")
    _validate_profile_overrides(payload)
    run_id, run_dir = run_store.create_run(task, metadata=run_metadata(EXPERIMENT_PROFILE))
    # Delegation starts at Maintainer's receipt and TaskSpec validation.
    try:
        validated = MaintainerAgent(lambda event: run_store.emit(run_id, event)).receive_issue(task)
    except ValueError as exc:
        run_store.update_run(run_id, status="failed", decision=str(exc))
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    threading.Thread(target=_execute_run, kwargs={"run_id": run_id, "run_dir": run_dir, "validated_task": validated, "experiment_profile": EXPERIMENT_PROFILE}, daemon=True).start()
    return {"run_id": run_id, "status": "queued", "url": f"/runs/{run_id}"}


def _run_batch(batch_id: str, task_ids: list[str]) -> None:
    batch_store.update(batch_id, status="running", started_at=datetime.now(timezone.utc).isoformat())
    try:
        batch = batch_store.get(batch_id) or {}
        dataset_key = batch.get("dataset")
        for position, task_id in enumerate(task_ids, start=1):
            task = task_store.get(task_id, dataset_key)
            if task is None:
                batch_store.update_item(batch_id, task_id, status="failed", error_detail="로컬 캐시에서 태스크를 찾을 수 없습니다.")
                continue
            run_id, run_dir = run_store.create_run(
                task,
                metadata={
                    "batch_id": batch_id,
                    "batch_position": position,
                    "batch_size": len(task_ids),
                    **run_metadata(batch.get("experiment_profile", EXPERIMENT_PROFILE)),
                },
            )
            batch_store.update_item(batch_id, task_id, status="running", run_id=run_id, started_at=datetime.now(timezone.utc).isoformat())
            try:
                validated = MaintainerAgent(lambda event: run_store.emit(run_id, event)).receive_issue(task)
                run_config = batch_store.get(batch_id) or {}
                _execute_run(run_id, run_dir, validated, experiment_profile=run_config.get("experiment_profile", EXPERIMENT_PROFILE))
                run = run_store.get_run(run_id) or {}
                batch_store.update_item(
                    batch_id,
                    task_id,
                    status=run.get("status", "failed"),
                    decision=run.get("decision"),
                    error_detail=run.get("error_detail"),
                    finished_at=run.get("finished_at"),
                )
            except Exception as exc:
                message = f"{type(exc).__name__}: {exc}"
                run_store.update_run(run_id, status="failed", decision=message, error_type=type(exc).__name__, error_detail=str(exc), finished_at=datetime.now(timezone.utc).isoformat())
                batch_store.update_item(batch_id, task_id, status="failed", error_detail=message, finished_at=datetime.now(timezone.utc).isoformat())
            batch_store.update(batch_id, current_position=position, current_task_id=task_id)
    except Exception as exc:
        batch_store.update(batch_id, error_detail=f"{type(exc).__name__}: {exc}")
    finally:
        batch_store.update(batch_id, status="completed", finished_at=datetime.now(timezone.utc).isoformat(), current_task_id=None)


@app.post("/api/batches", status_code=202)
def start_batch(payload: dict[str, Any]):
    raw_task_ids = payload.get("task_ids")
    if not isinstance(raw_task_ids, list) or not raw_task_ids:
        raise HTTPException(status_code=422, detail="task_ids에 하나 이상의 태스크 ID를 선택하세요.")
    task_ids = list(dict.fromkeys(item for item in raw_task_ids if isinstance(item, str)))
    if not task_ids or len(task_ids) > 100:
        raise HTTPException(status_code=422, detail="배치 태스크는 1개 이상 100개 이하로 선택하세요.")
    _validate_profile_overrides(payload)
    dataset_key = _validate_profile_dataset(payload.get("dataset"))
    for task_id in task_ids:
        try:
            task = task_store.get(task_id, dataset_key)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if task is None:
            raise HTTPException(status_code=404, detail=f"로컬 캐시에 태스크가 없습니다: {task_id}")
        if task.get("dataset") != DATASETS[dataset_key]:
            raise HTTPException(status_code=422, detail=f"선택 데이터셋 {dataset_key}에 속하지 않는 태스크입니다: {task_id}")
    batch = batch_store.create(task_ids)
    batch_store.update(batch["batch_id"], dataset=dataset_key, experiment_profile=EXPERIMENT_PROFILE, **run_metadata(EXPERIMENT_PROFILE))
    threading.Thread(target=_run_batch, args=(batch["batch_id"], task_ids), daemon=True).start()
    return {"batch_id": batch["batch_id"], "status": "queued", "url": f"/batch#{batch['batch_id']}"}


@app.get("/api/batches/{batch_id}")
def batch_details(batch_id: str):
    try:
        batch = batch_store.get(batch_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if batch is None:
        raise HTTPException(status_code=404, detail="Batch not found")
    items = []
    for item in batch.get("items", []):
        current = dict(item)
        run_id = current.get("run_id")
        if run_id:
            run = run_store.get_run(run_id)
            if run:
                current.update({key: run.get(key) for key in ("status", "current_step", "current_message", "error_detail", "decision") if run.get(key) is not None})
                current["run_url"] = f"/runs/{run_id}"
        items.append(current)
    return {**batch, "items": items}


@app.post("/runs/{run_id}/llm-response", status_code=202)
def submit_llm_response(run_id: str, payload: dict[str, Any]):
    try:
        record = run_store.get_run(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if record is None:
        raise HTTPException(status_code=404, detail="Run record not found")
    if record.get("status") != "failed":
        raise HTTPException(status_code=409, detail="실패 상태의 실행만 수동 LLM 응답으로 재개할 수 있습니다.")
    try:
        failure_text = run_store.read_artifact(run_id, "failure.json")
        failure = json.loads(failure_text)
    except (FileNotFoundError, ValueError, json.JSONDecodeError):
        failure = {"failed_step_id": record.get("failed_step_id"), "manual_response_step": record.get("manual_response_step")}
    step_id = failure.get("manual_response_step") or record.get("manual_response_step") or failure.get("failed_step_id") or record.get("failed_step_id")
    if step_id not in {"localization.files_infer", "localization.infer", "patch.propose"}:
        raise HTTPException(status_code=409, detail=f"수동 응답으로 재개할 수 없는 실패 단계입니다: {step_id or 'unknown'}")
    response_text = payload.get("response", "")
    if not isinstance(response_text, str) or not response_text.strip():
        raise HTTPException(status_code=422, detail="response에 LLM의 JSON 응답을 붙여 넣으세요.")
    try:
        run_dir = run_store._run_dir(run_id)
        profile = json.loads((run_dir / "experiment_profile.json").read_text(encoding="utf-8"))
        runner = S0WorkflowRunner(project_root=PROJECT_ROOT, run_dir=run_dir, emit=lambda _event: None, experiment_profile=profile)
        runner.submit_manual_response(step_id, response_text)
        task_spec = json.loads((run_dir / "task_spec.json").read_text(encoding="utf-8"))
    except (ValueError, json.JSONDecodeError, OSError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    run_store.emit(run_id, {
        "step_id": "workspace.prepare",
        "agent": "operator",
        "status": "running",
        "message": "수동 LLM 응답을 저장했습니다. 결정론 단계를 재구성한 뒤 이 응답을 사용합니다.",
        "resume_failed_step": failure.get("failed_step_id"),
        "resume_target_step": step_id,
        "artifact": f"manual_responses/{step_id}.json",
    })
    old_failure = run_dir / "failure.json"
    if old_failure.is_file():
        history_dir = run_dir / "failure_history"
        history_dir.mkdir(exist_ok=True)
        history_target = history_dir / f"failure-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')}.json"
        old_failure.replace(history_target)
    run_store.update_run(
        run_id,
        status="running",
        decision=f"{step_id} 수동 응답으로 재개",
        error_detail=None,
        error_type=None,
        failed_step_id=None,
        manual_response_step=None,
        manual_response_available=False,
    )
    threading.Thread(target=_execute_run, kwargs={
        "run_id": run_id,
        "run_dir": run_dir,
        "validated_task": task_spec,
        "resuming": True,
        "experiment_profile": profile,
    }, daemon=True).start()
    return {"run_id": run_id, "status": "running", "url": f"/runs/{run_id}"}


@app.get("/runs/{run_id}", response_class=HTMLResponse)
def run_details(request: Request, run_id: str):
    try:
        record = run_store.get_run(run_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if record is None:
        raise HTTPException(status_code=404, detail="Run record not found")
    failure_info = None
    diagnostics = None
    manual_prompt = ""
    manual_response_text = ""
    manual_step = record.get("manual_response_step") or record.get("failed_step_id")
    try:
        failure_info = json.loads(run_store.read_artifact(run_id, "failure.json"))
        manual_step = failure_info.get("manual_response_step") or failure_info.get("failed_step_id") or manual_step
    except (FileNotFoundError, ValueError, json.JSONDecodeError):
        pass
    try:
        diagnostics = json.loads(run_store.read_artifact(run_id, "llm_diagnostics.json"))
    except (FileNotFoundError, ValueError, json.JSONDecodeError):
        pass
    if manual_step in {"localization.files_infer", "localization.infer", "patch.propose"}:
        prompt_name = {
            "localization.files_infer": "file_localizer_manual_prompt.txt",
            "localization.infer": "localizer_manual_prompt.txt",
            "patch.propose": "developer_manual_prompt.txt",
        }[manual_step]
        try:
            manual_prompt = run_store.read_artifact(run_id, prompt_name)
        except (FileNotFoundError, ValueError):
            pass
        try:
            manual_response_text = run_store.read_artifact(run_id, f"manual_responses/{manual_step}.json")
        except (FileNotFoundError, ValueError):
            pass
    progress = _workflow_progress(record.get("events", []))
    current_step = next((step for step in progress if step["status"] == "running"), None)
    if record.get("status") == "failed":
        failed_step_id = (failure_info or {}).get("failed_step_id") or record.get("failed_step_id")
        current_step = next((step for step in progress if step["id"] == failed_step_id), current_step)
    return templates.TemplateResponse(
        request=request,
        name="run_detail.html",
        context={
            "run": record,
            "workflow_progress": progress,
            "current_step": current_step,
            "failure": failure_info,
            "llm_diagnostics": diagnostics,
            "manual_prompt": manual_prompt,
            "manual_response_text": manual_response_text,
            "manual_step": manual_step,
            "manual_resume_allowed": record.get("status") == "failed" and manual_step in {"localization.files_infer", "localization.infer", "patch.propose"} and bool(manual_prompt),
        },
    )


@app.get("/runs/{run_id}/artifact/{artifact_path:path}", response_class=PlainTextResponse)
def artifact(run_id: str, artifact_path: str):
    try:
        return run_store.read_artifact(run_id, artifact_path)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Artifact not found") from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
