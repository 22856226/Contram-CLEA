# Runtime Patch Set

The public release contains one shared CONTRAMEM renderer and two runtime
paths.

## Shared Renderer

`render_agent_prompt_skill_function_runtime.py` loads:

- `skill_memory_bank.jsonl` or `runtime_skill_view_active.jsonl`;
- optional `skill_index.jsonl`;
- `function_memory_bank.jsonl`;
- optional `runtime_policy.json`.

It performs compact task-start retrieval. Time-only pinned slots and
function-intent filtering activate only when requested by the mounted runtime
policy.

## Standard Path

`rtm_tool_guard.py` adds matching Function Card guidance before app calls.
Execution, Search, Ambiguity, and Adaptability enable this path.
`standard_runtime/Dockerfile` installs the renderer and guard over a clean
upstream OpenClaw image.

## Time Path

`time_runtime/` contains the clean temporal overlay used by both no-memory and
memory Time evaluations. It provides the simulated clock and neutral timer
notifications.

See `docs/RUNTIME_INTEGRATION.md` for installation and fairness checks.
