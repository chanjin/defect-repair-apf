# defect-repair-apf

Research repository for comparing Agentless-style defect repair with APF-AJD role-based implementations.

## Implementations

- `implementations/apf_ajd/s0_stateless/`: current S0 prototype. Its explicit workflow is in `apf_ajd/core/s0_workflow.py`; LLM generation defaults to `mock_fixture`, while embedding retrieval uses the configured local Ollama embedding model. The mock intentionally produces no patch and cannot yield an accepted repair.
- `implementations/agentless_local/`: reserved for a separately implemented Agentless procedure. It is not included as a completed implementation yet.

## Shared code policy

`shared/` is deliberately an extraction area, not a pre-designed framework. As Agentless and APF implementations are developed, move a function here only after reuse and compatible behavior are demonstrated. Keep orchestration, prompts, role responsibilities, and experiment policies implementation-specific.

## Install and launch current S0

From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -e .
cd implementations/apf_ajd/s0_stateless
python -m apf_ajd web
```

See `implementations/apf_ajd/s0_stateless/docs/README-S0-LOCAL-RUN.md` and `S0-구현기준명세.md` for dataset, Ollama embedding, SWE-bench Docker, and workflow details. Local datasets, run artifacts, embedding indexes, task workspaces, and secrets are excluded from Git.
