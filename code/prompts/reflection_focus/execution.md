# Current ability: Execution

## Core Invariant
Execution tasks are evaluated by whether the agent converts verified
prerequisites into the complete required write set. The central failure mode is
not insufficient exploration; it is an incorrect, incomplete, duplicated, or
misordered state-changing action.

## Reconstruct
- Which target records, entities, files, events, contacts, products, or messages
  were selected?
- Which reads established that target set and the write arguments?
- Which writes were required by the user request?
- Which writes were actually performed, in what order, and on which targets?
- Did one read result imply multiple downstream writes?

## Diagnose Contrasts
Look for decisive divergences in:
- target-set filtering before writes;
- write coverage across all eligible records;
- duplicate, extra, or missing write actions;
- dependency order, such as updating before resolving the correct ID;
- final claims that contradict the observed write set;
- successful runs that delayed writes until prerequisites were fixed.

## Write High-Value Deltas
A strong Execution delta states:
- the prerequisite state before writing;
- the coverage obligation for the write set;
- the ordering or completion condition;
- any verifier/write-count feedback that distinguishes pass from fail.

Avoid weak deltas that merely say "verify before writing" without specifying
the target set, required write family, or completion condition.
