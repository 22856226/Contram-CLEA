# ACE Fidelity Contract

## Upstream Reference

This adaptation was designed against:

- ACE paper: <https://arxiv.org/abs/2510.04618>
- official repository: <https://github.com/ace-agent/ace>
- inspected root commit: `bcb7cea0504afad6f55fec4845dd4864c9f9eee7`
- pinned AppWorld submodule commit: `9f3e92155345a9159f3a8b25abc334eeca05b545`

ACE is released under Apache-2.0. No upstream source file is vendored here; the
implementation below re-expresses the released behavior for GAIA2.

## Frozen Primary Profile

The primary profile is `appworld_release_add_only_matched_evidence`.

The secondary released-style profile is `appworld_release_add_only_no_gt`.
The code requires each profile to use its named evidence mode, preventing a
run from being mislabeled by changing only a config field.

It preserves the released AppWorld path:

1. A Generator executes one task with the current complete playbook.
2. A Reflector analyzes one trajectory at a time.
3. A Curator receives that reflection and the complete current playbook.
4. The Curator emits only `ADD` operations or an empty operation list.
5. Lightweight code assigns stable bullet IDs and applies local additions.
6. The next trajectory sees the updated complete playbook.
7. Evaluation injects the frozen complete playbook at task start.

The frozen construction uses exactly one epoch. In the pinned AppWorld
submodule, `experiments/code/ace/run.py` defaults `num_epochs` to `1`; the
released no-GT offline adaptation config also sets `num_epochs: 1` explicitly,
while the with-GT config inherits the same default. Both frozen profiles here
therefore require `num_epochs=1` and reject any other value rather than silently
creating a paper-style multi-epoch variant.

For the matched-evidence comparison, previously collected reference
trajectories stand in for Generator rollouts. This holds evidence constant with
CONTRAMEM while preserving ACE's single-trajectory learning unit. It must be
reported as **ACE (matched evidence)**, not as an exact reproduction of ACE's
fresh-rollout adaptation cost.

## Preserved Method Boundaries

- No same-task cross-model packet is ever shown to the Reflector or Curator.
- Source-model identity is not rendered into construction prompts.
- The playbook is a single bullet collection, not Function and Skill Cards.
- There is no title/tag BM25 retrieval, app prior, top-k selection, pre-tool
  guard, JIT function guidance, state trigger, or dynamic reinjection.
- The Curator does not receive CONTRAMEM operations such as `PATCH_CARD`,
  `MERGE_CARD`, or `NARROW_TRIGGER`.
- Ability routing selects one independently built playbook. It is experimental
  partitioning, not within-bank retrieval.

The evaluation config mounts the selected ability directory directly at
`/opt/gaia2_memory`. Ability parsing remains recorded for auditability, but a
metadata-layout mismatch cannot redirect the run to another ability or hide the
flat playbook from the renderer. A zero-API canary must pass before paid runs.

## Necessary GAIA2 Adaptations

- Python code cells become ordered GAIA2 function calls.
- REPL outputs become tool observations and environment notifications.
- AppWorld API exceptions become GAIA2 tool errors.
- `Supervisor.complete_task()` becomes the final agent response.
- AppWorld API schemas become GAIA2 function schemas already present in the
  common agent prompt.
- AppWorld unit feedback becomes either natural execution feedback (`no_gt`) or
  compact, de-identified verifier labels (`matched_feedback`). Raw judge prose,
  oracle actions, hidden answers, and scenario files are never rendered.

These are interface substitutions, not additions to ACE's learning algorithm.

## Released-Code and Paper Distinction

The ACE paper describes helpful/harmful counters, semantic de-duplication,
pruning, and grow-and-refine behavior. The inspected AppWorld reproduction path
accepts only `ADD` operations and removes active counters from persisted
playbook lines. This baseline follows the released AppWorld code path.

A future `ACE-paper-grow-refine` condition may implement the broader paper
mechanism, but it must be labeled and evaluated separately. It must not be
silently substituted for the primary profile.

## Feedback Profiles

- `matched_feedback` (primary): gives ACE the same compact outcome categories
  available during CONTRAMEM construction. This isolates the memory-learning
  mechanism.
- `no_gt` (secondary): exposes only task text, ordered execution, observations,
  tool errors, notifications, and the final response. This is closer to the
  released no-GT AppWorld prompt.

Neither profile exposes hidden oracle state or exact expected answers.
