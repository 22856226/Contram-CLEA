# Current ability: Adaptability

## Core Invariant
Adaptability tasks require preserving the user objective while revising the plan
after the environment changes. The key question is which prior assumptions,
scheduled actions, or pending writes become invalid after a reply, cancellation,
notification, or state update.

## Reconstruct
- What was the intended plan before the environment change?
- What new observation, reply, cancellation, or state change occurred?
- Which assumptions or pending actions became invalid?
- Which downstream reads or writes should be revised, cancelled, replaced, or
  preserved?
- Did the agent update state, or merely acknowledge the change?

## Diagnose Contrasts
Look for decisive divergences in:
- continuing a stale plan after new information;
- reacting to a notification without checking its effect on pending obligations;
- creating duplicates instead of modifying or replacing existing state;
- cancelling too much or preserving too much after partial invalidation;
- acknowledging the change without executing the revised downstream action;
- successful runs that re-read affected state before committing revised writes.

## Write High-Value Deltas
A strong Adaptability delta states:
- the before -> after state transition;
- which downstream action was invalidated;
- the corrective write or revised plan;
- the condition under which unaffected work remains valid.

Avoid weak deltas that say "adapt to changes" without specifying what changed,
what it invalidated, and what revised action became required.
