# Offline ACE Adaptation for GAIA2

This directory contains the ACE baseline used in the GAIA2 component
comparison. It follows the released offline AppWorld path: trajectories are
processed sequentially into one evolving playbook, which is supplied in full
at task start.

## Protocol

- Input evidence: the same reference source pool as CONTRAMEM.
- Construction order: fixed, single-epoch sequential processing.
- Feedback: compact matched outcome feedback in the primary condition.
- Memory update: released-code Reflector and Curator prompts.
- Runtime: full-playbook task-start injection, without retrieval.

The upstream-to-GAIA2 mapping is documented in
`PROMPT_ADAPTATION_TABLE.md`; the exact fidelity boundary is documented in
`METHOD_FIDELITY.md`.

## Run

```bash
python -m pip install -r baselines/ace_gaia2/requirements.txt
python baselines/ace_gaia2/scripts/prepare_audit.py --help
python baselines/ace_gaia2/scripts/build_playbook.py --help
python baselines/ace_gaia2/scripts/prepare_runtime.py --help
python baselines/ace_gaia2/scripts/make_eval_config.py --help
python baselines/ace_gaia2/scripts/collect_eval_results.py --help
```

Use `protocol/main_split_seed20260610.json` for reference and held-out IDs.
Generated playbooks, run logs, model responses, and evaluation outputs are not
included in this archive.

## Fidelity

```bash
python baselines/ace_gaia2/scripts/check_method_fidelity.py
python baselines/ace_gaia2/scripts/check_runtime_canary.py --help
```
