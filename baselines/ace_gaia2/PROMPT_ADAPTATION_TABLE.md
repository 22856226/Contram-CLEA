# Prompt Adaptation Table

This table records the complete conceptual diff between the released ACE
AppWorld prompts and the GAIA2 baseline. "Preserved" means the ACE method is
unchanged. "Interface substitution" means only the benchmark vocabulary or
artifact format changed. "Integrity guard" is shared experimental hygiene and
does not add task-solving knowledge.

## Frozen Upstream Source Map

All upstream paths below refer to ACE root commit
`bcb7cea0504afad6f55fec4845dd4864c9f9eee7` and its AppWorld submodule commit
`9f3e92155345a9159f3a8b25abc334eeca05b545`.

| Local artifact | Frozen upstream source | Adaptation status |
|---|---|---|
| `prompts/runtime_playbook_block.md` | `experiments/prompts/appworld_react_generator_prompt.txt`, Playbook block | Same full-playbook instruction; AppWorld REPL onboarding is replaced by GAIA2's native agent prompt. |
| `prompts/reflector_no_gt.md` | `experiments/prompts/appworld_react_reflector_no_gt_prompt.txt` | Same single-attempt diagnosis and five-field output; evidence names are replaced by GAIA2 actions/observations. |
| `prompts/reflector_matched_feedback.md` | `experiments/prompts/appworld_react_reflector_with_gt_prompt.txt` | Same Reflector role, but raw ground-truth code/test prose is deliberately replaced by the compact feedback available to CONTRAMEM. |
| `prompts/curator.md` | `experiments/prompts/appworld_react_curator_prompt.txt` | Same full-playbook novelty check, allowed sections, `ADD` operation, and empty-list no-op. |
| `prompts/initial_playbook.txt` | `experiments/playbooks/appworld_initial_playbook.txt` | Same section taxonomy and all environment-applicable seed rules, translated to GAIA2 interfaces. |
| `src/ace_gaia2/playbook.py` | `experiments/code/ace/playbook.py` and `experiments/code/ace/adaptation_react.py` | Same stable ID assignment and released-code `ADD`-only operation surface. |

The local prompt wording is not represented as a verbatim copy. It preserves
the released prompt's roles, evidence slots, demonstrations, output contracts,
and update semantics while replacing only environment-specific vocabulary and
adding leakage/privacy guards required for a held-out GAIA2 experiment.

| Component | Released ACE AppWorld intent | GAIA2 realization | Classification | Why it does not advantage or weaken ACE |
|---|---|---|---|---|
| Generator environment | Multi-step Python REPL agent | Existing GAIA2 OpenClaw tool-use agent | Interface substitution | Both are the benchmark-native execution loop. |
| Runtime playbook | Complete playbook appears before the current task | Complete ability-specific playbook appears once in the initial GAIA2 prompt | Preserved | No retrieval or intermediate hint is introduced. |
| Generator instruction | Read the playbook and use relevant sections | Same instruction around `PLAYBOOK BEGIN/END` | Preserved | Selection remains implicit in the target model. |
| API discovery | `apis.api_docs` calls and AppWorld API examples | Existing GAIA2 tool list and function schemas in the common prompt | Interface substitution | No extra function documentation is supplied by ACE. |
| Executed program | Generated Python code | Ordered `App.function` calls | Interface substitution | The Reflector sees the native action representation of each benchmark. |
| Execution feedback | REPL output and exceptions | Tool observations, tool errors, and environment notifications | Interface substitution | Both are naturally observed execution signals. |
| Completion | `apis.supervisor.complete_task()` | Final user-facing agent response | Interface substitution | Both mark termination in their native runner. |
| Reflection unit | One generated trajectory | One audit-normalized GAIA2 trajectory | Preserved | No other model's trajectory is visible in the call. |
| Reflector context | Current complete playbook plus one attempt | Current complete playbook plus one attempt | Preserved | Full-context comparison remains unchanged. |
| Reflector output | Error, root cause, correction, key insight | Same five-field JSON contract with concise evidence-grounded analysis | Preserved | Only JSON robustness and chain-of-thought hygiene changed. |
| Reflector few-shot pattern 1 | Reject indirect relationship inference; use the owning app as source of truth | Replace AppWorld Phone/Venmo names with benchmark-neutral GAIA2 Contacts/message evidence | Interface substitution | The demonstrated abstraction is unchanged; no task answer or GAIA2 scenario is introduced. |
| Reflector few-shot pattern 2 | Do not truncate paginated data with an arbitrary fixed loop | Express the same lesson as offset/page exhaustion for GAIA2 collection reads | Interface substitution | ACE retains its original completeness prior rather than losing prompt guidance during porting. |
| Ground-truth-free profile | Natural execution feedback, no solution code | Natural tool/environment feedback, no verifier labels | Preserved | This is the direct no-GT counterpart. |
| Matched-feedback profile | Not the released no-GT cell | Compact verifier categories also available to CONTRAMEM | Controlled extension | It is explicitly labeled and equalizes evidence between methods. |
| Curator input | Task, attempt, reflection, complete playbook | Same information in GAIA2 form | Preserved | No top-k preselection is performed. |
| Curator decision | Add missing insight or return no additions | `ADD` or empty operations | Preserved | The released AppWorld operation surface is retained. |
| Curator examples | Convert the same source-of-truth and pagination reflections into additions only when absent | Keep those two operation patterns with GAIA2-neutral vocabulary | Interface substitution | Demonstration strength is preserved without adding CONTRAMEM operations. |
| Curator sections | Strategies, API use, snippets, mistakes, workflows, verification, troubleshooting, others | Same taxonomy; "API" refers to GAIA2 functions | Interface substitution | Section semantics remain unchanged. |
| Deterministic apply | Assign ID and append under a section | Assign ID and append under a section | Preserved | No semantic merge or CONTRAMEM operation is added. |
| Source identity | Not required for the lesson | Model and path retained in offline provenance but omitted from prompts | Integrity guard | Prevents source-model labels from becoming shortcuts. |
| Hidden oracle data | Not part of no-GT prompt | Scenario files, oracle events, expected answers, and raw judge prose excluded | Integrity guard | Prevents benchmark leakage for every method. |
| Privacy | Upstream prompt is permissive | Curator is told to generalize names, IDs, dates, and copied text | Integrity guard | It prevents task-instance memorization rather than teaching a solution. |
| Ability handling | One AppWorld playbook | One playbook per known GAIA2 ability | Experimental matching | CONTRAMEM also learns and routes ability-specific procedural memory. |
| Runtime retrieval | None in released AppWorld reproduction | None | Preserved | Full playbook is always injected. |
| Pre-tool/JIT memory | None | None | Preserved | No CONTRAMEM runtime mechanism leaks into ACE. |
| Initial context | AppWorld seed rules and section headers | Preserve every environment-applicable seed rule using GAIA2-native interfaces | Interface substitution | ACE keeps its released initialization strength; no learned CONTRAMEM rule is added. |
| Context budget | Full playbook subject to the ACE context budget | Full playbook, validated against an 80k estimated-token ceiling | Preserved | The primary condition is not token-matched or retrieved. |

## Initial Playbook Rule Map

| Upstream seed rule | GAIA2 treatment | Reason |
|---|---|---|
| Close generated Python code fences | Not applicable | GAIA2/OpenClaw emits shell tool calls, not AppWorld Python code cells. |
| Inspect API specifications before a call | Map `apis.api_docs.show_api_doc` to the command's `--help` surface | Direct interface replacement. |
| Execute small chunks and verify before irreversible changes | Preserve as a small-step/read-before-write rule | Same operational invariant. |
| Use Supervisor/Phone for account and relationship data | Preserve only the Phone-to-Contacts source-of-truth part | GAIA2 has no Supervisor credential API; Contacts is the corresponding people store. |
| Reuse Python variables between code cells | Not applicable | GAIA2 calls are shell interactions and do not share an AppWorld Python REPL namespace. |
| Traverse every page | Map `page_index` to observed offset/limit or equivalent exhaustion | Same collection-completeness invariant. |
| Example credentials and variables are stale | Not applicable | The GAIA2 base prompt contains no copied credential example. |
| Call `Supervisor.complete_task` | Map to GAIA2's direct final response contract | Direct termination-interface replacement. |

## Reviewer-Facing Summary

The adaptation changes the *surface language* required to represent a GAIA2
episode but preserves the *causal learning procedure*: one trajectory is
reflected upon, a Curator compares the lesson against the complete playbook,
and only local additions are persisted. In contrast, CONTRAMEM explicitly
groups heterogeneous trajectories for the same task and retrieves structured
Function/Skill Cards at runtime. The comparison therefore isolates
cross-trajectory contrast and memory structure rather than prompt formatting.
