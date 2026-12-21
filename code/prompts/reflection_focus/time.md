# Current ability: Time

## Core Invariant
Time tasks test whether an agent can preserve obligations across asynchronous
events, waits, notifications, deadlines, and fallback conditions. A timed
obligation is not closed by saying it is being monitored; it closes only through
the required observation, deadline condition, or side-effect write.

## Reflection Focus
Reconstruct the temporal obligation graph: what opens each obligation, which
event anchors its timer, what observation/deadline/missing-trigger condition
closes it, what bounded monitoring is justified, and which fallback or delayed
write must happen before finalization.

Diagnose decisive contrasts: premature finalization, status messages used as
wait markers, wrong date/time anchors, polling without new evidence or a stop
rule, missed/duplicated/mistimed fallbacks, and claims of completion before the
required side effects are actually performed.

## Write High-Value Deltas
A strong Time delta states the obligation, timer anchor, closure condition,
monitoring boundary, fallback action, required side effects, and finalization
condition. It teaches reusable timing discipline rather than hard-coding one
scenario's schedule.
