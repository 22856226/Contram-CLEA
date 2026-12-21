# Current ability: Search

## Core Invariant
Search tasks are solved by constructing the right evidence chain and then
answering directly. Reads may vary, but correctness depends on bounding the
candidate set, applying filters/joins/aggregations in the right dependency
order, and stopping once the answer is determined.

## Reconstruct
- How was the candidate set formed?
- Which app/source defined the entities, and which app/source supplied their
  attributes?
- Which filters, joins, aggregations, rankings, thresholds, or tie-breaks were
  applied?
- When did the answer become uniquely determined?
- Did the agent answer directly, or did it perform an unrelated write?

## Diagnose Contrasts
Look for decisive divergences in:
- broad candidate sets treated as task-specific sets;
- joins performed before entity identity was fixed;
- aggregation before all filters were applied;
- ranking or tie-break errors;
- repeated reads that added no new evidence;
- finalizing through Messages/Email/Calendar instead of direct user response;
- continuing to search after enough evidence was available.

## Write High-Value Deltas
A strong Search delta states:
- how to bound the candidate set;
- the required evidence dependency order;
- the stopping condition or final-answer shape;
- any efficiency contrast from shorter successful runs.

Avoid weak deltas that say "search more carefully" without naming the missing
candidate-set, join, aggregation, or finalization decision.
