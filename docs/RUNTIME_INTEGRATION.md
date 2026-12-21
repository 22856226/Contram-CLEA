# Runtime Integration

CONTRAMEM memory is soft guidance. Live app observations, environment state,
and verifier-visible writes remain authoritative.

## Standard Runtime

The four standard abilities use:

- `patches/render_agent_prompt_skill_function_runtime.py`
- `patches/rtm_tool_guard.py`

The renderer performs task-start retrieval. The guard provides matching
Function Card guidance immediately before app calls and suppresses repeated
full-card delivery within a scenario.

After the upstream build produces `localhost/gaia2-oc:latest`, preserve that
clean image and build the standard CONTRAMEM overlay:

```bash
podman tag localhost/gaia2-oc:latest localhost/gaia2-oc:upstream
podman build \
  --build-arg BASE_IMAGE=localhost/gaia2-oc:upstream \
  -f patches/standard_runtime/Dockerfile \
  -t localhost/gaia2-oc:contramem-standard \
  .
```

Use `scripts/13_prepare_runtime_memory.py` to create a policy with pre-tool
Function guidance enabled.

## Time Runtime

Time uses the files in `patches/time_runtime/`:

- `AGENTS_TEMPLATE.md`: documents event and timer notification semantics;
- `gaia2_adapter.py`: emits bounded, task-blind timer notifications while the
  scenario is running and protects against empty temporal finals;
- `launch.mjs`: exposes the authoritative simulated clock to model requests;
- `Dockerfile`: builds the Time image from the standard OpenClaw image.

Build it from the repository root after the standard image exists:

```bash
podman build \
  --build-arg BASE_IMAGE=localhost/gaia2-oc:contramem-standard \
  -f patches/time_runtime/Dockerfile \
  -t localhost/gaia2-oc:contramem-time \
  .
```

The same Time image must be used for both no-memory and memory conditions.
Timer notifications contain only the current simulated time and tick count;
they do not inspect task text or prescribe actions.

The Time runtime policy disables pre-tool guidance, may pin a small number of
validated universal Skill Cards at task start, and optionally repeats one
finalization card near the last timer boundary.

## Runtime Memory Contract

Mount one directory at `/opt/gaia2_memory`:

```text
function_memory_bank.jsonl
skill_memory_bank.jsonl
runtime_policy.json
```

The no-memory condition must not mount this directory. The config renderer
enforces that distinction.

## Smoke Checks

Before a full run:

1. render one no-memory and one memory config for the same scenario;
2. confirm model, image, timeout, judge, and manifest are identical;
3. confirm only the memory config contains the read-only volume;
4. inspect the first memory trace for a task-start retrieval block;
5. for standard abilities, inspect one matching app call for pre-tool
   Function guidance;
6. for Time, confirm both conditions receive the same neutral timer format.
