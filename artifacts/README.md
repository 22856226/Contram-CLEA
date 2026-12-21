# GAIA2/ARE Reproducibility Artifacts

This directory contains the compact artifacts needed to audit the GAIA2/ARE
results reported for CONTRAMEM:

- frozen runtime memory banks;
- one minimal record per released scenario-condition pair;
- checksums and card counts for every bank;
- scripts that reproduce the paper tables and validate the release.

The release is intentionally limited to GAIA2/ARE. AppWorld uses a separate
runtime and artifact pipeline.

## Layout

```text
memory_banks/gaia2/
  contramem/                 Shared three-model bank
  self_memory/               Per-target self-memory banks
  ablations/
    same_model_x3/           GPT-5.5 three-rollout bank
    reflector_append_only/   Curator ablation banks
results/
  gaia2_scenario_results.csv
  gaia2_memory_bank_manifest.csv
  gaia2_paper_targets.json
scripts/
  reproduce_gaia2_tables.py
  validate_release.py
```

The shared CONTRAMEM checkpoint contains 74 Function Cards and 256 Skill
Cards: 59 Execution, 62 Search, 47 Ambiguity, 37 Adaptability, and 51 Time.
Each Time checkpoint also includes the runtime policy that selects its fixed
universal cards and late finalization reminder.

## Minimal Result Schema

`gaia2_scenario_results.csv` has eight columns:

| Column | Meaning |
|---|---|
| `benchmark` | Benchmark name |
| `split` | `reference` or `heldout` |
| `model` | Evaluated target model |
| `ability` | GAIA2 ability |
| `condition` | Evaluation condition |
| `scenario_id` | Public benchmark scenario identifier |
| `success` | Verifier outcome, encoded as `0` or `1` |
| `agent_events` | Number of agent-level trajectory events |

The main no-memory, self-memory, and CONTRAMEM cells contain 40 unique
scenarios each.

Records are limited to the anonymized audit fields listed above.

## Reproduce the Tables

From the repository root:

```bash
python artifacts/scripts/reproduce_gaia2_tables.py
```

The script prints Markdown versions of:

- the main held-out table;
- the reference-split table;
- the GPT-5.5 component study;
- the raw retrieval, AWM, and ACE comparison;
- held-out agent-event efficiency;
- paired flips and the McNemar statistic.

It also checks the Curator ablation and the reported memory-bank sizes. To run
all checks without printing the tables:

```bash
python artifacts/scripts/validate_release.py
```

The validator verifies row pairing, paper-value agreement, JSONL validity,
card-ID uniqueness, bank checksums, Time policy references, and the absence of
private paths or credential-like strings.

## Runtime Use

For one ability, mount the corresponding directory containing
`skill_memory_bank.jsonl` together with its Function bank. The shared
CONTRAMEM checkpoint uses the single global
`contramem/function_memory_bank.jsonl`; self-memory checkpoints retain the
ability-local Function bank used by their reported evaluation. The Function
file present in each Time directory is inactive because its runtime policy
disables pre-tool memory; the model-specific Skill bank is the active
self-memory component. For Time, also mount `runtime_policy.json` and use the
temporal runtime described in
[`docs/RUNTIME_INTEGRATION.md`](../docs/RUNTIME_INTEGRATION.md).
