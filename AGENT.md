# Implementation philosophy

Prefer simple, local, explicit, and visually readable code.

* Make the smallest change necessary to complete the task.
* Preserve the existing structure and style unless refactoring is explicitly requested.
* Inline simple one-off logic instead of creating unnecessary helper functions.
* Do not introduce helpers, wrappers, classes, or abstractions unless they are reused or clearly improve readability.
* Avoid excessive line wrapping and deeply nested multi-line expressions.
* Prefer a few clear intermediate variables over complicated comprehensions or nested function calls.
* Longer lines are acceptable when they are easier to read; do not enforce strict 79-character wrapping at the expense of clarity.
* Do not refactor or clean up unrelated code while implementing a change.

## Avoid speculative defensive code

* Trust existing internal invariants, call contracts, and framework guarantees.
* Do not add guards, validation, fallbacks, or error handling for states that cannot occur under the existing code path.
* Do not invent hypothetical edge cases or future requirements that are not supported by the current code, data, or task.
* Validate primarily at real system boundaries, such as user input, external APIs, files, network responses, or genuinely untrusted data.
* Do not repeatedly validate values that have already been validated or are guaranteed by upstream code.
* Prefer letting an internal invariant violation fail clearly rather than silently recovering with a fallback.
* Do not add `try/except`, default values, compatibility shims, or fallback paths merely to make the code appear more robust.
* Do not preserve legacy behavior or backwards compatibility unless the task explicitly requires it.
* If unsure whether a case can actually occur, inspect the existing call sites and data flow instead of adding defensive logic speculatively.
