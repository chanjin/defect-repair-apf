"""Maintainer entry point: receive a delegated issue before S0 execution."""

from __future__ import annotations

from typing import Any, Callable


class MaintainerAgent:
    def __init__(self, emit: Callable[[dict[str, Any]], None]):
        self.emit = emit

    def receive_issue(self, task_spec: dict[str, Any]) -> dict[str, Any]:
        self.emit({
            "step_id": "maintainer.receive_issue",
            "agent": "maintainer",
            "status": "completed",
            "message": f"결함 미션 접수: {task_spec.get('instance_id', 'unknown')}",
            "artifact": "TaskSpec",
        })
        required = ("instance_id", "repo", "base_commit", "problem_statement")
        missing = [key for key in required if not task_spec.get(key)]
        if missing:
            raise ValueError(f"Maintainer가 받은 TaskSpec에 필수 값이 없습니다: {', '.join(missing)}")
        normalized = {
            "task_id": task_spec["instance_id"],
            "dataset": task_spec.get("dataset", ""),
            "repo_id": task_spec["repo"],
            "base_commit": task_spec["base_commit"],
            "problem_statement": task_spec["problem_statement"],
            "version": task_spec.get("version"),
            "execution_budget": {"llm_calls": 2},
            "maintainer_interpretation": {
                "reported_problem": task_spec["problem_statement"],
                "repair_objective": "보고된 결함을 코드베이스에서 국지화하고, 범위가 제한된 패치와 검증 근거를 제출한다.",
                "repository_anchor": {
                    "repo_id": task_spec["repo"],
                    "base_commit": task_spec["base_commit"],
                },
            },
        }
        self.emit({
            "step_id": "intake.validate",
            "agent": "maintainer",
            "status": "completed",
            "message": "TaskSpec 필수 항목과 실행 예산을 확인했습니다.",
            "artifact": "ValidatedTaskSpec",
        })
        self.emit({
            "step_id": "maintainer.interpret_issue",
            "agent": "maintainer",
            "status": "completed",
            "message": "이슈 설명, 대상 저장소, 기준 커밋, 수리 목표를 TaskSpec으로 구조화했습니다.",
            "artifact": "maintainer_interpretation.json",
        })
        self.emit({
            "step_id": "maintainer.assign_localizer",
            "agent": "maintainer",
            "status": "completed",
            "message": "Localizer에 결함 설명과 기준 커밋을 전달하고 관련 파일 후보 및 근거를 요청했습니다.",
            "artifact": "localization_assignment.json",
        })
        return normalized
