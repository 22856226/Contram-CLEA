# Prompt Inventory

The release keeps the final prompt interfaces required to rebuild CONTRAMEM
memory. It does not include exploratory prompt variants.

## Function Card Builder

`code/prompts/function_card_final_builder_prompt.md`

The builder receives evidence for one observed `App.function`. It produces a
compact card describing the function's behavior, arguments, returns, common
misuse patterns, and side effects. Claims must be supported by observed
evidence.

## Standard Skill Reflector

`code/prompts/skill_reflector_prompt.md`

The Reflector receives one task contrast packet containing multiple attempts
at the same task. It identifies the decision boundary that explains a
correctness, recovery, or efficiency difference and emits at most three
candidate deltas.

`code/prompts/reflection_focus/*.md` supplies a small ability-specific focus
block for Execution, Search, Ambiguity, Adaptability, or Time.

## Standard Skill Curator

`code/prompts/skill_curator_prompt.md`

The Curator compares each delta with a small retrieved neighborhood from the
existing bank. It performs the smallest supported local update and may reject
redundant or weak deltas.

## Time Variant

The Time path uses:

- `skill_reflector_prompt_time.md`
- `skill_curator_prompt_time.md`
- `skill_merge_sweep_prompt_time.md`

The Time Reflector additionally distinguishes `ability_universal` from
`scenario_family` guidance, treats notifications and timer mechanics as
observable evidence, and can learn from progress differences when all source
runs fail. The Time Curator preserves this scope and receives a compact bank
summary. The merge-sweep prompt is used once after construction to review
candidate duplicate clusters.

These changes are isolated to the Time build; the four standard abilities use
the standard prompts unchanged.
