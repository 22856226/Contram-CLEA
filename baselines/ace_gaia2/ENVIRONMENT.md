# Reproduction Environment

## Isolation Boundary

All ACE-specific source, prompts, configs, tests, and generated artifacts live
under `baselines/ace_gaia2/`. The existing CONTRAMEM builder and runtime files
are inputs or comparison infrastructure only; the ACE code never imports a
Reflector, Curator, card schema, or retriever from that pipeline.

The only shared source utility is
`code/scripts/function_memory_utils.py::build_audit_record`, used strictly to
parse a copied GAIA2 scenario directory into an observed trajectory. The
resulting ACE prompt projection is implemented independently in
`src/ace_gaia2/trajectory.py`.

## Python

- Python 3.10 or newer.
- Dependencies: `openai` and `python-dotenv` from `requirements.txt`.
- Use the repository virtual environment when available:

```bash
source .venv/bin/activate
python -m pip install -r baselines/ace_gaia2/requirements.txt
```

## Secrets and Endpoints

The builder loads the repository `.env` without overriding already exported
variables. It requires only variable names, never literal keys in configs:

```text
AZURE_OPENAI_API_KEY
AZURE_OPENAI_BASE_URL
AZURE_GPT55_DEPLOYMENT  # optional alias; defaults to gpt-5.5
```

The evaluation config stores `api_key_env = "AZURE_OPENAI_API_KEY"`; it does
not serialize the key. The endpoint URL is not a credential, but is read from
`AZURE_OPENAI_BASE_URL` so provider wiring stays consistent with the existing
GAIA2 runner.

Prompt caching is enabled by Azure for supported deployments. The frozen build
config requests 24-hour retention and uses one stable, non-identifying cache
key per evidence profile. Actual hits are read from
`usage.prompt_tokens_details.cached_tokens`; no assumed cache rate is used in
the final measured cost report.

## Frozen Models

| Role | Model | Reasoning |
|---|---|---|
| Reflector | GPT-5.5 | high |
| Curator | GPT-5.5 | high |
| Primary target | GPT-5.5 | off |
| Judge | GPT-5.5 | existing GAIA2 judge configuration |

Using GPT-5.5-high for construction matches CONTRAMEM's memory-construction
model and prevents builder strength from becoming an uncontrolled variable.

## Frozen Data and Execution

- Source evidence: the balanced seed-20260610 reference trajectories.
- Primary source models: GPT-5.5, Claude Sonnet, and DeepSeek, 40 trajectories
  per model per ability.
- Learning order: deterministic shuffle with seed 100, then sequential updates
  to one playbook per ability.
- Construction schedule: exactly one epoch, matching the pinned released
  AppWorld path.
- Full-context budgets: 80k estimated playbook tokens and 900k estimated total
  prompt tokens. GPT-5.5 exposes a 1.05M-token API context window; the lower
  local guard leaves headroom for output and estimator error. The builder fails
  before a call rather than silently dropping old evidence or switching to
  retrieval.
- Evaluation: the corresponding held-out40 split, pass@1, concurrency 2,
  300-second runner timeout unless the matched main-table cell uses a documented
  ability-specific timeout.
- Runtime: the complete ability playbook is injected once in `AGENTS.md` before
  the Notifications section.

## Container Adapter

`scripts/install_renderer_adapter.py` is reversible and hash-checked. `--check`
does not modify the repository. `--apply` preserves the renderer present at
installation as `shared/render_agent_prompt_ace_base.py`, installs a thin ACE
wrapper, and adds one Dockerfile copy line. `--restore` restores both original
files and refuses to overwrite later edits unless `--force` is explicitly used
after review.

The adapter is inert when no `ace_playbook.txt` is mounted. ACE runtime mounts
must not contain any CONTRAMEM or raw-trajectory bank filenames; the fidelity
checker enforces this.
