# AWM Fidelity Contract

## Frozen upstream

This port follows the released Agent Workflow Memory code at commit
`8c0ff8cd11d648c8fceb99e4e42f37e3b75381b1`. Unmodified prompt snapshots and
their hashes are stored under `third_party/agent-workflow-memory/`.

The primary condition is the paper's **offline neural workflow induction**
pattern, implemented against the frozen released code rather than as a new
CONTRAMEM-like card system. In the paper's offline setting, all training
examples in a task group are concatenated into one induction prompt and the
resulting complete workflow library is fixed before test-time inference.

### Why the offline condition

We use AWM's offline condition because every memory method in the GAIA2 study
follows the same reference-build, freeze, held-out-evaluate protocol. Online AWM
instead learns while traversing the evaluation stream: its memory depends on
earlier held-out tasks, their order, and an auxiliary success evaluator. That
would no longer be a comparable pass@1 cell, and GAIA2's in-container verdict is
not exposed to the acting agent as a test-time learning signal. We therefore do
not report the WebArena online headline as if it were the matched baseline; an
online adaptation would be a separately labeled transductive experiment.

## Preserved AWM mechanisms

1. The induction unit is a group of successful task demonstrations.
2. Every demonstration contains a natural-language task and an ordered action
   trajectory.
3. The builder extracts recurring, reusable sub-routines across demonstrations.
4. A workflow must contain at least two steps.
5. Non-fixed values become descriptive variables; stable action names remain.
6. Similar or overlapping workflows should not be emitted.
7. The result is one plain-text workflow library for a task group.
8. The complete relevant library is injected at task start.

Generated blocks are segmented deterministically. A block that violates the
released prompt's explicit minimum of two action steps is retained in the raw
candidate artifact but excluded from the promoted library, with the exclusion
recorded in the build report.

There is no Reflector, Curator, Function Card, Skill Card, cross-model contrast,
failure reflection, verifier feedback, BM25, top-k retrieval, pre-tool hook,
JIT delivery, or dynamic reinjection in the primary AWM condition.

## GAIA2 interface adaptations

| Upstream AWM | GAIA2 port | Reason |
|---|---|---|
| Website group | Ability group | GAIA2 has abilities rather than websites; this is the nearest pre-execution grouping available to both train and held-out tasks. |
| Browser action | `App.function(args)` call | This is the native GAIA2 action interface. |
| Browser/environment text | Deterministic post-action result shape | Full GAIA2 tool returns can contain entire collections and would dominate context. No model-written summary is introduced. |
| Ground-truth or successful web trajectory | Verifier-passing reference trajectory | The same success-only evidence rule is used. |
| Concrete example values | Consistent de-identified placeholders | Prevents source-specific values from entering the released memory bank. |
| GPT-4o builder | GPT-5.5, high reasoning | Matches the memory-construction model used by the main method, so the comparison targets memory design rather than builder strength. |

The prompt semantics and output format are adapted from the released WebArena
induction instruction, while the grouping and frozen-library protocol follow
the paper's offline setting and released Mind2Web path. This is deliberate: the
former is the most explicit released LM workflow prompt, and the latter is the
AWM cell compatible with reference-only construction and held-out evaluation.

We considered grouping by app rather than ability. GAIA2 tasks routinely join
multiple apps in one workflow, so app-level grouping would either duplicate one
trajectory across several libraries or remove its cross-app ordering. Ability
is the nearest pre-execution group label available unchanged on both reference
and held-out tasks, and is also the grouping used by the other memory baselines.

The shared GAIA2 audit normalizer is used only to parse and de-identify artifacts.
Its contrast packets, evaluation summaries, card schemas, and retrieval logic are
not used.

## Evidence condition

The source pool is the same `40 reference tasks x 3 source models` pool available
to CONTRAMEM for Execution, Search, and Ambiguity. AWM natively keeps only
successful demonstrations, so the actual induction counts are lower and differ
by ability. This is described as **matched source pool**, not as an equal number
of usable trajectories.

All successful trajectories are retained, including distinct successful paths
for the same task. This is a generous matched-evidence adaptation: it gives AWM
every successful trajectory available in the source pool. Source-model identity
is stored only in the offline manifest and is not rendered into the prompt.

| Ability | Available successful trajectories | Distinct reference scenarios |
|---|---:|---:|
| Execution | 46 | 19 |
| Search | 63 | 31 |
| Ambiguity | 17 | 10 |

These counts are a consequence of AWM's success-only evidence rule, not an
additional sampling choice. They are reported alongside results so that lower
evidence coverage is not hidden behind the shared 120-trajectory-per-ability
source pool.

The released WebArena *online* script additionally samples by intent-template
identifier before each rebuild. GAIA2 exposes no equivalent public template
identifier, and that sampling rule is not part of the paper's offline protocol,
which uses all training examples in a group. The primary GAIA2 condition
therefore does not invent a proxy template label or silently discard successful
paths. Exact duplicate action signatures are counted in the preparation report
so a separately labeled deduplicated sensitivity analysis remains possible.

## Prompt fidelity

The five core sentences of the released WebArena instruction are preserved as
closely as the app/API interface permits. Changes are limited to:

- `web navigation tasks` to `GAIA2 application tasks`;
- browser actions to application API actions and environment states;
- additional leakage protection for names, IDs, answers, and verifier text;
- an App/API one-shot example with the same concrete-examples then
  summary-workflows structure.

The exact mapping is in `PROMPT_ADAPTATION_TABLE.md`.

## Runtime fidelity

The primary runtime condition mounts one ability-specific `awm_workflows.txt`
and appends the entire library to the task-start prompt. No similarity scorer is
called. A separate top-k variant could be studied, because the upstream
repository contains an auxiliary FAISS retriever, but it must be labeled as an
additional variant and cannot replace the full-library primary condition.

## Evaluation contract

- Memory source: reference only.
- Evaluation: the frozen 40-task held-out split.
- Target: GPT-5.5 with the same runner, verifier, timeout, and pass@1 policy as
  no-memory and CONTRAMEM.
- Infrastructure failures may be retried; model failures may not be unioned.
- One completed evaluation cell must use one bank hash.
- Report success, paired flips, exact McNemar p-value, agent events, construction
  tokens/cost, runtime bank tokens, and target-agent tokens/cost.
