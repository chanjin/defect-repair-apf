# APF-AJD S0 local bootstrap (declarative baseline + first T1 implementation)

This package presents the current S0 implementation artifacts in YAML, Jinja and JSON.

- `specs/apf.yaml`: canonical APF elements and relations.
- `specs/ajd_templates/*.yaml.j2`: role AJDs rendered with task-specific context.
- `workflow/s0.yaml`: readable S0 workflow DSL baseline.
- `workflow/s0.yaml.j2`: parameterized workflow template; only runtime configuration is dynamic, while S0 stage order and authority boundaries remain fixed.
- `llm_tasks/*_task.json`: concrete example JSON task requests.
- `llm_tasks/*_task.json.j2`: safe Jinja templates for generating per-task JSON requests (`tojson` values).
- `llm_tasks/*response.schema.json`: machine-checkable output contracts.
- `apf_ajd/substrate/repository.py` and `ast_tools.py`: first read-only deterministic T1 implementation.
- `S0-구현기준명세.md`: APF/AJD and S0 baseline.
- `LOCAL-EXECUTION-READINESS.md`: completion state and local implementation order.

The templates are declarative artifacts, not a functioning runtime. Jinja rendering with `StrictUndefined`, YAML/JSON loading, JSON Schema validation, AJD artifact models, CLI, Ollama client, patch gate, isolated workspaces, test execution and SWE-bench adapter remain to be implemented. Python 3.10+ is the current baseline. The substrate modules use only the standard library.
