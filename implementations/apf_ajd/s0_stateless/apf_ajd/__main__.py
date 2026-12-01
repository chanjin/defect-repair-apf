"""Command line entry point for the APF-AJD S0 local web interface."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from apf_ajd.application.task_store import LocalTaskStore


def main() -> None:
    parser = argparse.ArgumentParser(prog="apf-ajd")
    subparsers = parser.add_subparsers(dest="command", required=True)
    web = subparsers.add_parser("web", help="Start the local S0 web interface")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8000)
    web.add_argument("--reload", action="store_true")
    cache = subparsers.add_parser("cache-task", help="Copy one task from the local SWE-bench dataset into the task cache")
    cache.add_argument("--dataset", choices=("lite", "verified"), required=True)
    cache.add_argument("--task-id", required=True)
    cache.add_argument("--task-dir", default=os.environ.get("APF_AJD_TASKS_DIR"))
    args = parser.parse_args()

    if args.command == "web":
        try:
            import uvicorn
        except ImportError as exc:
            raise SystemExit(
                "Web dependencies are missing. Install them with: "
                "python -m pip install -r requirements-web.txt"
            ) from exc
        uvicorn.run("apf_ajd.web.app:app", host=args.host, port=args.port, reload=args.reload)
    elif args.command == "cache-task":
        project_root = Path(__file__).resolve().parents[1]
        task_dir = Path(args.task_dir) if args.task_dir else project_root / "data" / "swebench" / "tasks"
        dataset_root = Path(os.environ.get(
            "APF_AJD_LITE_DATASET_PATH",
            project_root.parent / "shared" / "datasets" / "swebench_lite",
        ))
        try:
            destination = LocalTaskStore(task_dir, dataset_root=dataset_root).cache_from_local(args.dataset, args.task_id)
        except (LookupError, RuntimeError, ValueError, FileNotFoundError) as exc:
            raise SystemExit(str(exc)) from exc
        print(f"태스크를 로컬 캐시에 저장했습니다: {destination}")


if __name__ == "__main__":
    main()
