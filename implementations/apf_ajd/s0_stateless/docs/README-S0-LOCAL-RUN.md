# APF-AJD S0 local task and workflow UI

## Local SWE-bench Lite dataset

The UI reads the already-downloaded Lite dataset from the shared project data
directory. By default, put `test.json` or `test.jsonl` in
`../shared/datasets/swebench_lite/` relative to `apf-ajd-s0/`:

```text
defect-repair/
├── shared/datasets/swebench_lite/test.json
└── apf-ajd-s0/
```

The dataset may be a JSON array, a JSON object with a `data`, `instances`, or
`test` array, or JSONL. The task loader exposes only issue and repository
anchor fields to agents; gold patches and test patches are filtered out. Set
`APF_AJD_LITE_DATASET_PATH` to override the default directory or point directly
to a JSON/JSONL file. `APF_AJD_TASKS_DIR` remains an optional cache for
individually copied, sanitized task records.

The web UI does not fetch tasks from Hugging Face. The batch page's local-list
check reads and validates the shared file. The CLI can copy one selected task
from that local dataset into the optional per-task cache:

```bash
python -m pip install -r requirements-s0.txt
python -m apf_ajd cache-task --dataset lite --task-id django__django-11099
```

The stateless experiment profile pins the benchmark to SWE-bench Lite. The
dataset file is shared by experiment versions; run artifacts, predictions,
workspaces, and any future agent memory remain version-specific.

Repository preparation uses two locations: `../shared/repo_cache/` stores one
bare Git mirror per upstream repository, and `workspaces/<instance_id>/<run_id>/`
contains that run's detached `base` worktree and isolated `developer` worktree.
The runner checks out the task's exact `base_commit`; later tasks for the same
repository reuse the shared mirror instead of cloning the repository again.
Set `APF_AJD_REPO_CACHE_DIR` or `APF_AJD_WORKSPACES_DIR` to override either
location. Do not edit files in `repo_cache` directly.

## Start the UI and run S0

The current profile uses `runtime.provider: mock_fixture`: no text-generation
API is called. Each LLM task still renders and saves its normal request and
prompt, then receives a deterministic placeholder response so the workflow and
schema gates can be inspected. The mock Localizer selects the first visible
tree paths and first supplied symbols; the mock Developer intentionally returns
an empty diff, so the run stops before patch application and cannot be accepted.
This prevents a dummy response from being mistaken for a repair. The mock
provider is recorded in `llm_diagnostics.json` and in the run UI.

To switch later to Ollama generation, set `runtime.provider` to
`ollama_native_chat` and configure the model, reasoning effort, context length,
temperature, and endpoint in the profile. The app then sends the rendered JSON
task to Ollama's native `/api/chat` endpoint with `think` and `options.num_ctx`
explicitly set. Each run stores a profile snapshot and SHA-256 fingerprint.
Cross-run LLM replay and cross-task memory retrieval are disabled in this
condition. The embedding retrieval step remains separate and still uses the
configured Ollama embedding endpoint/model.

The profile is currently marked `protocol_adaptation_in_progress`. S0 now follows
the Agentless file-localization order: it builds a bounded Python file tree,
asks the Localizer to rank files from that tree, retrieves embedding-similar
files, merges both candidate sources, and then asks for symbol-level locations
from AST skeletons. This adds one LLM call, so the current budget is three per
issue: file localization, symbol localization, and patch proposal (three
mocked tasks in the current profile; zero text-generation API calls). Multi-sample
edit localization and repair, reproduction-test generation, and test-based
patch ranking/selection are still pending; current runs should not be reported
as a full Agentless-method baseline.
S0 also uses a local embedding model for file localization. Install the profile
model once with `ollama pull embeddinggemma:300m` (Ollama 0.11.10 or later).
The first issue for a repository commit builds and caches embeddings for
eligible Python source files; later issues at the same commit reuse that index.
Set `APF_AJD_EMBEDDING_MODEL`, `APF_AJD_EMBEDDING_BASE_URL` (default
`http://localhost:11434/api`), and `APF_AJD_EMBEDDING_CACHE_DIR` to change the
model, Ollama endpoint, or cache location. EmbeddingGemma retrieval prefixes
are enabled by default; set `APF_AJD_EMBEDDING_PREFIX_MODE=none` for an embedder
that does not use them.

```bash
python -m apf_ajd web
```

Open `http://127.0.0.1:8000`, select a task from the local Lite file, load it, then click
**S0 실행**. The run is created when the Maintainer receives the issue. The
Maintainer records a structured interpretation and sends a localization
assignment to the Localizer. Events are written to `runs/<run_id>/events.jsonl`
and to the per-task state file `data/swebench/task_state/<instance_id>.json`.
The UI refreshes the run detail while processing and displays the event history
and generated artifacts.

The first localization prompt contains the issue and the complete deterministic,
hierarchical tree of Python source paths (no file contents). The profile uses
`file_tree_max_chars: 0` to include every eligible path;
`repository_tree.json` records total and shown file counts, truncation state,
and exact visible paths. The next step retrieves candidates across all eligible
Python source files by cosine similarity between issue text and code chunks
embedded locally by Ollama, then merges those with the tree-ranked files.
The merge keeps the two ranked lists and places files found by both methods
first; remaining ties preserve file-localization order followed by embedding
order. `merged_localization_candidates.json` records both input lists and the
final order. For every merged file, deterministic AST processing supplies class
and function signatures with bodies elided. The next Localizer task selects
symbols from these skeletons, and a deterministic gate checks that returned
paths and non-null symbols were actually supplied.
Test files and non-Python files are excluded from embedding retrieval.
`embedding_retrieval.json` records the model, cache hit, indexed file/chunk
counts, and ranked scores. The compressed vector index is stored under
`data/apf_ajd/embedding_index/` by default.

## Run multiple cached issues

Use **다중 태스크 실행** in the header or open `http://127.0.0.1:8000/batch`.
Select task IDs from the shared local dataset. The batch executes tasks
sequentially, creating an isolated run and workspace for each issue. If an LLM
call or output gate fails, the run keeps its prompt, response diagnostics,
events, and artifacts; the batch then advances to the next issue. Open the
failed task's **실행 상세 / 재개** link to copy a prompt and submit a manual
response later. A resumed run keeps the model recorded for that run. Batch
records are stored under `runs/batches/`, and each task's normal run record and
state file remain available for analysis.

To evaluate a different model, create a separately named profile revision and
run the same task IDs under that profile. Do not change the profile between
tasks within one experimental condition. A model comparison should use the same
issues and report resolved counts, LLM failures, and runtime.

## Diagnose an LLM failure and continue manually

When an LLM task or its immediate output validation fails, the run detail page
shows the failed workflow step, the exception, whether `local_ollama` was
called, model/runtime information, and the raw response when one was received.
It also displays a copyable manual prompt containing the task request and the
complete response JSON Schema. Paste that prompt into the local model UI or a
chat input, then paste the returned JSON object into **모델 응답 JSON** and
submit it. The runner validates the response against the same schema and
resumes the workflow. Earlier schema-valid LLM results are reused; deterministic
repository setup and gates are recomputed. A malformed response produces a new
failure detail so it can be corrected and submitted again.

Manual continuation is offered for file localization, symbol localization,
and patch generation, including their immediate deterministic output gates. It
does not provide a resume form for unrelated repository or runtime failures.

Set `APF_AJD_RUNS_DIR` and `APF_AJD_TASK_STATE_DIR` to move run records and
per-task state files. After the developer's static checks, the Maintainer now
creates a one-instance SWE-bench prediction from `patch_submission.json` and
invokes the SWE-bench v5 `swebench eval` CLI using the console script from the
same Python environment that runs the APF-AJD web app. The legacy
`python -m swebench.harness.run_evaluation` command keeps its older option set
and does not accept `--task-repo`. Install SWE-bench 5.0.1 or later
in that environment (`python -m pip install --upgrade 'swebench>=5.0.1'`) and confirm the
active interpreter sees that version (`python -m pip show swebench`). Restart the web app
after upgrading; an already running process keeps the previously imported harness.
The current SWE-bench harness uses
task-repository metadata; clone the official task repository and set
`APF_AJD_SWEBENCH_TASK_REPO` to that directory before starting the web app:

```bash
git clone --depth 1 https://github.com/SWE-bench/swe-bench-tasks.git ./swe-bench-tasks
export APF_AJD_SWEBENCH_TASK_REPO="$PWD/swe-bench-tasks"
```

Docker Desktop must be running. The harness uses one worker and has a default two-hour process timeout; override it
with `APF_AJD_SWEBENCH_TIMEOUT_SECONDS`. Prediction input, stdout, stderr,
integration report, and the harness's own evaluation logs are kept in the run
directory. A completed evaluation is `accepted` only if SWE-bench reports
`resolved: true`; a completed but unresolved patch is `rejected`. Missing
dataset metadata, unavailable harness, timeout, or missing evaluation report
leaves the run `blocked` with log artifact references.

## LLM response reuse

The stateless experiment profile disables cross-run LLM replay so a prior
task's model response cannot affect a later run. Manual resume still reuses
schema-validated responses and artifacts within the same run. Other profiles
may enable replay, but they must be treated as a different experimental
condition.
