# Repository guidance

- Preserve separate orchestration and experiment policies for Agentless and APF-AJD.
- Extract code into `shared/` incrementally, only when both implementations use the same behavior and stable interface.
- Keep the current S0 stateless workflow reproducible; mock LLM output is not a repair result.
- Record experiment configuration and generated artifacts per implementation. Do not commit local datasets, workspaces, run logs, embedding caches, model files, or secrets.
