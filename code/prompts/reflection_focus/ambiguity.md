# Current ability: Ambiguity

## Core Invariant
Ambiguity tasks require branch separation. The agent should execute safe,
fully-specified work, keep unsafe or underspecified branches open, and ask a
precise clarification that identifies the blocked action and missing decision.

## Reconstruct
- Which requested branches are safe and fully specified?
- Which branch is blocked by ambiguity, contradiction, missing information, or
  multiple valid interpretations?
- What exact decision, value, identity, time, file, property, event, or target is
  missing?
- Were safe branches completed before clarification?
- Did the final message accurately distinguish completed work from blocked work?

## Diagnose Contrasts
Look for decisive divergences in:
- blocking the entire task when only one branch is ambiguous;
- executing an unsafe branch without clarification;
- vague clarification requests that omit the blocked action or missing value;
- false completion claims while a branch remains unresolved;
- repeated clarification after the user/environment has supplied the missing
  decision;
- successful runs that preserve a branch ledger until the ambiguity closes.

## Write High-Value Deltas
A strong Ambiguity delta states:
- which work may proceed;
- which obligation must remain open;
- the concise shape of a verifier-friendly clarification;
- the condition that closes the blocked branch.

Avoid weak deltas that say "ask for clarification" without naming the blocked
branch, missing decision, and allowed safe work.
