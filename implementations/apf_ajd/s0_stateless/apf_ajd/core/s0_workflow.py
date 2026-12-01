"""Explicit composition of the S0 defect-repair workflow.

The workflow describes ordering and artifact handoff. Concrete repository,
LLM, patch, and benchmark effects are supplied by the runner as step functions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol


class S0Steps(Protocol):
    def _prepare_repository(self, task: dict[str, Any]) -> Path: ...
    def _inspect_repository(self, repo: Path, task: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]: ...
    def _localize(self, task: dict[str, Any], snapshot: dict[str, Any], context: list[dict[str, Any]]) -> dict[str, Any]: ...
    def _validate_localization(self, proposal: dict[str, Any], snapshot: dict[str, Any]) -> dict[str, Any]: ...
    def _make_work_order(self, task: dict[str, Any], report: dict[str, Any]) -> dict[str, Any]: ...
    def _prepare_developer_workspace(self, base_repo: Path, task: dict[str, Any]) -> Path: ...
    def _developer_context(self, repo: Path, task: dict[str, Any], report: dict[str, Any], work_order: dict[str, Any]) -> dict[str, Any]: ...
    def _propose_patch(self, task: dict[str, Any], report: dict[str, Any], work_order: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]: ...
    def _apply_patch(self, repo: Path, proposal: dict[str, Any], work_order: dict[str, Any]) -> dict[str, Any]: ...
    def _static_verify(self, repo: Path, applied: dict[str, Any]) -> dict[str, Any]: ...
    def _make_submission(self, repo: Path, applied: dict[str, Any], verification: dict[str, Any]) -> dict[str, Any]: ...
    def _maintainer_integration(self, task: dict[str, Any], base_repo: Path, submission: dict[str, Any], work_order: dict[str, Any]) -> dict[str, Any]: ...
    def _decision(self, integration: dict[str, Any]) -> dict[str, Any]: ...


@dataclass(frozen=True)
class S0Outcome:
    decision: dict[str, Any]
    artifacts: dict[str, Any]


def execute_s0(task: dict[str, Any], steps: S0Steps) -> S0Outcome:
    """Compose deterministic and LLM-backed steps in their S0 handoff order."""
    base_repo = steps._prepare_repository(task)
    snapshot, localization_context = steps._inspect_repository(base_repo, task)
    proposal = steps._localize(task, snapshot, localization_context)
    report = steps._validate_localization(proposal, snapshot)
    work_order = steps._make_work_order(task, report)

    developer_repo = steps._prepare_developer_workspace(base_repo, task)
    developer_context = steps._developer_context(developer_repo, task, report, work_order)
    patch_proposal = steps._propose_patch(task, report, work_order, developer_context)
    applied_patch = steps._apply_patch(developer_repo, patch_proposal, work_order)
    verification = steps._static_verify(developer_repo, applied_patch)
    submission = steps._make_submission(developer_repo, applied_patch, verification)

    integration = steps._maintainer_integration(task, base_repo, submission, work_order)
    decision = steps._decision(integration)
    return S0Outcome(decision, {
        "base_repository": base_repo,
        "repository_snapshot": snapshot,
        "localization_context": localization_context,
        "localization_proposal": proposal,
        "localization_report": report,
        "work_order": work_order,
        "developer_repository": developer_repo,
        "developer_context": developer_context,
        "patch_proposal": patch_proposal,
        "applied_patch": applied_patch,
        "verification": verification,
        "submission": submission,
        "integration_report": integration,
    })
