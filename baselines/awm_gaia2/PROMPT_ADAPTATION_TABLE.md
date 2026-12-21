# AWM Prompt Adaptation Table

The left column identifies the released AWM requirement. The middle column is
the GAIA2 rendering. The right column states whether the change is semantic or
only an environment-interface substitution.

| Released AWM element | GAIA2 adaptation | Status |
|---|---|---|
| “Given a list of web navigation tasks” | “Given a list of GAIA2 application tasks” | Interface substitution only. |
| Natural-language instruction plus series of actions | Natural-language instruction plus ordered `App.function` actions and result states | Interface substitution only. |
| Find repetitive subsets across multiple tasks | Preserved directly | Unchanged method. |
| Each workflow is a commonly reused sub-routine | Preserved directly | Unchanged method. |
| Do not generate similar or overlapping workflows | Preserved directly | Unchanged method. |
| At least two steps per workflow | Preserved directly and machine-validated | Unchanged method plus validation. |
| Replace non-fixed input text and button strings with descriptive variables | Replace non-fixed entities, dates, IDs, query text, and message content with descriptive variables | Interface substitution. |
| Keep invariant browser element IDs where stable | Keep invariant app/function names and documented enum values | Interface substitution. Raw entity IDs are not stable across GAIA2 tasks. |
| Generate enough workflows to cover the demonstrations | Preserved directly | Unchanged method. |
| WebArena concrete examples followed by Summary Workflows | Synthetic GAIA2 API examples followed by Summary Workflows | Format preserved; domain content replaced. |
| Raw concrete web values appear in demonstrations | Consistently de-identified GAIA2 values appear in demonstrations | Privacy/leakage guard required by this benchmark. |
| No explicit output leakage instruction | Do not copy names, exact IDs, task answers, or verifier text | Added guard; does not provide task-solving knowledge. |
| Website-specific full workflow file is appended to the agent prompt | Ability-specific full workflow file is appended at task start | Closest available grouping and identical delivery semantics. |

The primary condition follows the paper's offline setting: one full-group
induction call and one fixed, full workflow library at inference. The
template-ID sampling in the released WebArena online script is not imported,
because GAIA2 has no corresponding public template identifier and manufacturing
one would change the evidence-selection method.

More precisely, the induction wording and workflow syntax are taken from the
released WebArena prompt, whereas the single full-group call and frozen
test-time library follow the paper's offline protocol and released Mind2Web
pipeline. The adaptation therefore combines an official prompt with an official
AWM operating mode; it does not introduce a new induction or update mechanism.

## Deliberately not imported from CONTRAMEM

The GAIA2 prompt does not ask for `title`, `applies_when`, `tags`, a `core_rule`,
completion conditions, evidence fields, Function Cards, or Curator operations.
It does not compare passes with failures. The output remains AWM's plain-text
workflow library.

## Upstream snapshots

The following files are retained verbatim for audit:

- `third_party/agent-workflow-memory/webarena_instruction.txt`
- `third_party/agent-workflow-memory/webarena_one_shot.txt`
- `third_party/agent-workflow-memory/mind2web_instruction_action.txt`
- `third_party/agent-workflow-memory/mind2web_one_shot_action.txt`

Their SHA-256 hashes are frozen in `UPSTREAM_SNAPSHOT.json` and checked by
`scripts/check_method_fidelity.py`.
