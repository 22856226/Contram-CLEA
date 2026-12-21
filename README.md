# CONTRAMEM for GAIA2/ARE

This repository contains the code and prompts for **CONTRAMEM**, a
training-free framework that distills same-task trajectory contrasts into
compact procedural memory for tool-using agents.

This release includes memory construction, retrieval, runtime integration,
sanitized configuration helpers, the fixed paper split, frozen memory banks,
and compact scenario-level evaluation records. The GAIA2/ARE benchmark is
installed separately.

## Method at a Glance

Multiple source agents attempt the same reference tasks. CONTRAMEM compares
their successful, failed, recovered, and efficient trajectories, then builds:

- **Function Cards**, which summarize observed app-function behavior and safe
  use;
- **Skill Cards**, which capture reusable decision rules, completion
  conditions, failure patterns, and recovery strategies.

A Reflector proposes evidence-grounded Skill deltas. A Curator applies local
`ADD`, `PATCH`, `MERGE`, `NARROW`, `DEPRECATE`, or `NOOP` updates. At runtime,
the target agent receives only a small task-relevant subset of the bank.

## Adapting CONTRAMEM to Other Benchmarks

Our GAIA2 experiments suggest that comparing one attempt each from three
different models on the same task can provide richer learning signals than
comparing three attempts from a single model.

What agents need to learn and how to represent that knowledge depend on
the benchmark. We designed Function Cards and Skill Cards for computer-use
agents. When adapting CONTRAMEM to another domain, use these cards as a
starting point and adjust their fields to capture the decisions, actions,
and completion conditions that matter for your tasks.

## Supported GAIA2 Paths

The release separates two evaluation paths:

| Path | Abilities | Runtime | Default timeout |
|---|---|---|---:|
| Standard | Execution, Search, Ambiguity, Adaptability | GAIA2/OpenClaw plus CONTRAMEM renderer and pre-tool guard | 300 s |
| Time | Time | Shared temporal runtime for both no-memory and memory conditions | 900 s |

### Timing in GAIA2

The four standard abilities use GAIA2/OpenClaw with the CONTRAMEM integration.
On Time tasks, we found that host timestamps could conflict with the simulated
clock and mislead agents about deadlines. This release provides a single Time
runtime for both conditions. It tells agents to use GAIA2's simulated clock
and sends task-independent timer notifications with and without memory.

Time uses the same Reflector and Curator with specialized prompts, optional
consolidation at the end of construction, and slots for broadly applicable
Skill Cards. With memory enabled, the runtime can also attach a Skill Card
reminder to the last three timer notifications.

Procedural memory yielded limited gains on Time tasks. An open question is
how to combine memory with runtime mechanisms that track pending actions,
monitor changes, and act before deadlines.

## Repository Layout

```text
code/prompts/        Function and Skill construction prompts
code/schemas/        JSON schemas for normalized artifacts
code/scripts/        Offline construction, validation, retrieval, and ablations
configs/templates/   Sanitized runner and Time policy templates
patches/             Standard and Time runtime integration
scripts/             Local setup, config rendering, and convenience entry points
src/rtm_gaia2/       Shared Python utilities
baselines/           AWM and ACE adaptations used in the component study
docs/                Setup and reproduction instructions
protocol/            Fixed reference and held-out scenario IDs
artifacts/           Frozen banks, minimal results, and table reproduction
```

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip setuptools wheel
pip install -e . --no-build-isolation

cp .env.example .env
python scripts/09_configure_keys.py
python scripts/10_test_model_keys.py --provider all
```

Then:

1. install GAIA2/ARE as described in
   [docs/GAIA2_SETUP.md](docs/GAIA2_SETUP.md);
2. collect no-memory reference trajectories from the desired source agents;
3. follow [docs/PIPELINE.md](docs/PIPELINE.md) to construct memory;
4. install the appropriate runtime path from
   [docs/RUNTIME_INTEGRATION.md](docs/RUNTIME_INTEGRATION.md);
5. render no-memory and memory runner configs with
   `scripts/11_render_gaia2_run_config.py`.

## Reproduction Boundary

To reconstruct the paper protocol, use
[`protocol/main_split_seed20260610.json`](protocol/main_split_seed20260610.json)
for every compared condition. Frozen paper banks and compact results are under
[`artifacts/`](artifacts/README.md).

No-memory and memory conditions must differ only in the mounted memory
directory. For Time, both conditions must additionally use the same temporal
runtime image.

## Prompts

The main prompt inventory is:

- `function_card_final_builder_prompt.md`
- `skill_reflector_prompt.md`
- `skill_curator_prompt.md`
- `reflection_focus/*.md`
- `skill_reflector_prompt_time.md`
- `skill_curator_prompt_time.md`
- `skill_merge_sweep_prompt_time.md`

See [docs/PROMPTS.md](docs/PROMPTS.md).

## Release Boundary

The reviewed paper artifacts are under [`artifacts/`](artifacts/README.md).
Third-party benchmark files, private configuration, and credentials are not
redistributed.
