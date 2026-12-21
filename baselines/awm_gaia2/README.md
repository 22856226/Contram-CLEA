# Offline AWM Adaptation for GAIA2

This directory contains the Agent Workflow Memory (AWM) baseline used in the
GAIA2 component comparison. It preserves the offline AWM mechanism while
replacing browser actions with GAIA2 app calls.

## Protocol

- Input evidence: the same reference source pool as CONTRAMEM.
- Usable evidence: successful trajectories only, following AWM.
- Grouping: one induction group per GAIA2 ability.
- Construction: one workflow-induction call per group.
- Runtime: inject the complete induced workflow library at task start.
- Excluded components: no contrast, Function Cards, Curator, or retrieval.

The adapted and frozen upstream prompts are under `prompts/` and
`third_party/agent-workflow-memory/`. `PROMPT_ADAPTATION_TABLE.md` documents
each environment-only change.

## Run

Install the package requirements, then inspect each command before launching:

```bash
python -m pip install -r baselines/awm_gaia2/requirements.txt
python baselines/awm_gaia2/scripts/prepare_success_examples.py --help
python baselines/awm_gaia2/scripts/build_workflow_bank.py --help
python baselines/awm_gaia2/scripts/prepare_runtime.py --help
python baselines/awm_gaia2/scripts/make_eval_config.py --help
python baselines/awm_gaia2/scripts/collect_eval_results.py --help
```

Use `protocol/main_split_seed20260610.json` for reference and held-out IDs.
Generated examples, workflow banks, run logs, and evaluation outputs are not
included in this archive.

## Fidelity

See `METHOD_FIDELITY.md` for the offline-vs-online boundary and
`PROMPT_ADAPTATION_TABLE.md` for the prompt mapping. The runtime canary and
method-fidelity checks are:

```bash
python baselines/awm_gaia2/scripts/check_method_fidelity.py
python baselines/awm_gaia2/scripts/check_runtime_canary.py --help
```
