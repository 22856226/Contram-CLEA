# CONTRAMEM Reproduction Pipeline

Run all commands from the repository root. Paths in this document are
placeholders. Frozen paper artifacts are under `artifacts/`; new working
outputs should be written to a separate local run directory.

## 1. Collect Reference Trajectories

Run each source agent without memory on the same fixed reference manifest.
Render one local config per model:

```bash
python scripts/11_render_gaia2_run_config.py \
  --profile gpt55 \
  --ability execution \
  --condition no-memory \
  --subset-manifest <manifests/execution_reference.json> \
  --output-dir <runs/reference/gpt55/execution> \
  --config-out <configs/generated/gpt55_execution_reference.toml>
```

Repeat with `--profile claude` and `--profile deepseek`, and for each ability.
Execute each rendered config with the GAIA2 runner:

```bash
cd "$ARE_ROOT/gaia2-cli"
runner/.venv/bin/gaia2-runner run-config \
  --config <absolute-path-to-rendered-config>
```

For Time source trajectories, use `--ability time`; the config renderer
selects the temporal image and 900-second timeout automatically.

Provider failures and incomplete artifacts should be rerun before memory
construction rather than labeled as agent failures.

## 2. Normalize the Source Pool

The normalizer accepts multiple nested run roots:

```bash
python code/scripts/01_build_audit_trajectories.py \
  --input-root <runs/reference/gpt55> \
  --input-root <runs/reference/claude> \
  --input-root <runs/reference/deepseek> \
  --output <memory_builds/audit_normalized_trajectories.jsonl>
```

The expected per-scenario artifacts are typically `events.jsonl`,
`trace.jsonl`, `result.json`, and `agent_response.txt`. The script discovers
them recursively; it does not assume one flat results file.

Optional architecture validation:

```bash
python code/scripts/13_validate_release_architecture.py \
  --audit <memory_builds/audit_normalized_trajectories.jsonl> \
  --summary-json <memory_builds/validation/architecture_summary.json> \
  --report-md <memory_builds/validation/architecture_report.md>
```

## 3. Build the Global Function Bank

```bash
python code/scripts/02_extract_function_observations.py \
  --audit <memory_builds/audit_normalized_trajectories.jsonl> \
  --output <memory_builds/function_observations.jsonl>

python code/scripts/03_build_function_prompt_inputs.py \
  --observations <memory_builds/function_observations.jsonl> \
  --output-root <memory_builds/function_prompt_inputs>

python code/scripts/04_build_function_cards.py \
  --store <memory_builds/function_prompt_inputs> \
  --output <memory_builds/function_memory_bank.jsonl> \
  --model gpt-5.5 \
  --reasoning-effort high
```

The Function bank is shared across abilities. Validate it before continuing:

```bash
python code/scripts/05_validate_function_cards.py \
  --cards-root <memory_builds/function_card_outputs> \
  --memory-bank <memory_builds/function_memory_bank.jsonl> \
  --output-dir <memory_builds/validation/functions>
```

## 4. Build the Four Standard Skill Banks

Use the convenience entry point once per ability:

```bash
scripts/12_build_ability_skill_bank.sh \
  execution \
  <memory_builds/audit_normalized_trajectories.jsonl> \
  <memory_builds/function_memory_bank.jsonl> \
  <memory_builds/skills/execution>
```

Repeat for `search`, `ambiguity`, and `adaptability`. These builds use the
standard Reflector, Curator, and ability focus block.

The final bank is written under:

```text
<output_root>/<timestamp>/memory_banks/<ability>/skill_memory_bank.jsonl
```

## 5. Build the Time Skill Bank

Run the same entry point with `time`:

```bash
scripts/12_build_ability_skill_bank.sh \
  time \
  <memory_builds/audit_normalized_trajectories.jsonl> \
  <memory_builds/function_memory_bank.jsonl> \
  <memory_builds/skills/time>
```

This selects the Time Reflector and Curator prompts. Review candidate duplicate
clusters without model calls:

```bash
python code/scripts/12_consolidate_time_skill_bank.py \
  --bank <time/skill_memory_bank.jsonl>
```

If the review is sensible, build the consolidated bank:

```bash
python code/scripts/12_consolidate_time_skill_bank.py \
  --bank <time/skill_memory_bank.jsonl> \
  --apply \
  --out <time/skill_memory_bank_consolidated.jsonl> \
  --audit-log <time/consolidation_audit.jsonl>
```

## 6. Validate and Preview Retrieval

```bash
python code/scripts/08_validate_skill_memory_bank.py \
  --skill-bank <skill_memory_bank.jsonl> \
  --function-bank <memory_builds/function_memory_bank.jsonl> \
  --output-dir <memory_builds/validation/ability>

python code/scripts/06_build_task_contrast_packets.py \
  --audit <memory_builds/audit_normalized_trajectories.jsonl> \
  --output <memory_builds/task_contrast_packets.jsonl> \
  --min-trajectories 3 \
  --max-spans-per-trajectory 24

python code/scripts/11_preview_runtime_memory_retrieval.py \
  --packets <memory_builds/task_contrast_packets.jsonl> \
  --skill-bank <skill_memory_bank.jsonl> \
  --function-bank <memory_builds/function_memory_bank.jsonl> \
  --output-dir <memory_builds/retrieval_preview>
```

## 7. Assemble Runtime Memory

For a standard ability:

```bash
python scripts/13_prepare_runtime_memory.py \
  --ability search \
  --function-bank <memory_builds/function_memory_bank.jsonl> \
  --skill-bank <search/skill_memory_bank.jsonl> \
  --out <runtime_memory/search>
```

For Time, pass up to two validated `ability_universal` card IDs. A
finalization card may also be repeated near the final timer boundary:

```bash
python scripts/13_prepare_runtime_memory.py \
  --ability time \
  --function-bank <memory_builds/function_memory_bank.jsonl> \
  --skill-bank <time/skill_memory_bank_consolidated.jsonl> \
  --pin-card <skill-card-id> \
  --late-tick-card <skill-card-id> \
  --out <runtime_memory/time>
```

The output directory contains:

```text
function_memory_bank.jsonl
skill_memory_bank.jsonl
runtime_policy.json
```

## 8. Run Held-Out Evaluation

Render paired configs against the same held-out manifest:

```bash
python scripts/11_render_gaia2_run_config.py \
  --profile gpt55 \
  --ability search \
  --condition no-memory \
  --subset-manifest <manifests/search_heldout.json> \
  --output-dir <runs/eval/gpt55/search/no_memory> \
  --config-out <configs/generated/gpt55_search_no_memory.toml>

python scripts/11_render_gaia2_run_config.py \
  --profile gpt55 \
  --ability search \
  --condition memory \
  --memory-dir <runtime_memory/search> \
  --subset-manifest <manifests/search_heldout.json> \
  --output-dir <runs/eval/gpt55/search/contramem> \
  --config-out <configs/generated/gpt55_search_contramem.toml>
```

Repeat for target models and abilities. For Time, both configs automatically
use the same temporal image; only the memory condition mounts
`runtime_memory/time`.
