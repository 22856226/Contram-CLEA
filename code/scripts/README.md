# Script Map

## Core Construction

- `01_build_audit_trajectories.py`: normalize nested GAIA2 run artifacts.
- `02_extract_function_observations.py`: extract observed app-function calls.
- `03_build_function_prompt_inputs.py`: aggregate evidence per function.
- `04_build_function_cards.py`: build the global Function bank.
- `06_build_task_contrast_packets.py`: group same-task source trajectories.
- `07_build_skill_memory_bank.py`: run Reflector and Curator updates.
- `10_runtime_memory_retriever.py`: deterministic runtime retrieval.

## Time Construction

- `12_consolidate_time_skill_bank.py`: optional dry-run/apply consolidation
  sweep for the completed Time bank.

Time-specific behavior in script `07` is activated only when a Time prompt
containing `bank_summary_json` is selected. Standard builds remain on the
standard path.

## Validation and Preview

- `05_validate_function_cards.py`
- `08_validate_skill_memory_bank.py`
- `09_build_runtime_skill_view.py`
- `11_preview_runtime_memory_retrieval.py`
- `13_validate_release_architecture.py`

These scripts check generated artifacts before evaluation. They are not part
of the deployed agent.

## Ablation Support

- `14_build_raw_compact_trajectory_bank.py`
- `15_preview_raw_compact_retrieval.py`

These implement the compact raw-trajectory retrieval baseline and are not
required for CONTRAMEM itself.

## Shared Modules

- `function_memory_utils.py`
- `skill_memory_utils.py`
- `llm_call_helper.py`
