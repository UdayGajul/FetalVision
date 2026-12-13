# Pull Request Review Checklist

Use this checklist for each review. Check only items that apply; mark the rest **N/A**. Review the change in context, not just the diff, and prioritize findings by impact.

## 1. Understand the change

- [ ] I understand the problem, intended behavior, and acceptance criteria.
- [ ] The implementation matches the PR description and stays within the stated scope.
- [ ] I checked relevant callers, dependencies, configuration, and surrounding code.
- [ ] Any changed API, schema, data format, or user-facing behavior is intentional and compatible.
- [ ] Generated files, dependency updates, and unrelated changes are justified.
- [ ] I know what could regress and which paths deserve the closest review.

## 2. Correctness and behavior

- [ ] The code implements the intended behavior for normal inputs and expected workflows.
- [ ] Conditions, comparisons, ordering, state transitions, and calculations are correct.
- [ ] Return values, errors, side effects, and resource lifetimes are handled consistently.
- [ ] State remains consistent across retries, partial failures, cancellation, and repeated calls.
- [ ] Async work, concurrency, and transaction boundaries are safe and correctly ordered.
- [ ] The implementation preserves existing contracts or deliberately updates all affected callers.
- [ ] Failure cases are surfaced clearly; failures are not silently ignored or reported as success.

## 3. Security and privacy

- [ ] Inputs are validated and safely handled at trust boundaries.
- [ ] Authorization is enforced for every relevant operation; access is limited to the required scope.
- [ ] Sensitive values (credentials, tokens, personal data) are not exposed in logs, errors, URLs, or responses.
- [ ] Secrets and environment-specific values are not committed or given unsafe defaults.
- [ ] Data access is scoped correctly; queries and file operations cannot cross intended boundaries.
- [ ] Untrusted content is safely encoded or parameterized for its output context.
- [ ] Authentication, session handling, and security-sensitive configuration follow project conventions.
- [ ] New dependencies and external services are necessary, maintained, and appropriately trusted.
- [ ] Security-relevant failures are handled without leaking sensitive implementation details.

## 4. Performance and resource use

- [ ] The change avoids unnecessary repeated work, expensive queries, and avoidable network or disk I/O.
- [ ] Collection processing, pagination, batching, and caching are appropriate for expected data sizes.
- [ ] Time and memory use remain reasonable for typical and worst-case inputs.
- [ ] Resources (connections, files, locks, processes, subscriptions) are released on success and failure.
- [ ] Concurrency does not introduce contention, unbounded queues, duplicate work, or resource exhaustion.
- [ ] Any performance trade-off is justified and measured where impact could be material.

## 5. Readability and maintainability

- [ ] Names describe intent, and the code follows established project conventions.
- [ ] The implementation is straightforward; complexity and duplication are justified.
- [ ] Responsibilities and boundaries are clear; abstractions are useful rather than incidental.
- [ ] Comments explain non-obvious intent or constraints and remain accurate.
- [ ] Errors and logs provide actionable context without being noisy or sensitive.
- [ ] Public interfaces, configuration, and user-facing behavior are documented where needed.
- [ ] Related documentation, examples, and migration notes are updated.

## 6. Tests and verification

- [ ] Tests cover the changed behavior, including important failure paths.
- [ ] Tests assert observable outcomes and would fail if the behavior regressed.
- [ ] Regression tests cover the reported bug or newly introduced contract.
- [ ] Tests are deterministic, isolated, and do not depend on undeclared local state or network services.
- [ ] The right targeted test suite, type check, linter, or build has been run.
- [ ] Any skipped or failing checks are explained, with follow-up work identified.
- [ ] Test fixtures and mocks reflect realistic behavior and do not hide integration failures.

## 7. Edge cases and compatibility

- [ ] Empty, missing, null, malformed, duplicate, and unusually large inputs are handled.
- [ ] Boundary values, rounding, overflow, time zones, locale, and encoding are considered where relevant.
- [ ] Retries, timeouts, rate limits, offline behavior, and partial completion are handled where relevant.
- [ ] Old and new data, clients, configuration, and persisted state remain compatible or have a migration path.
- [ ] Platform, runtime, browser, and dependency-version differences are considered where supported.
- [ ] Accessibility and localization are preserved for user-facing changes.
- [ ] Defaults, feature flags, rollout, and rollback behavior are safe.

## 8. Operational readiness

- [ ] The change is observable through appropriate logs, metrics, or traces without exposing sensitive data.
- [ ] Alerts, dashboards, runbooks, and operational procedures are updated if behavior or failure modes change.
- [ ] Deployment order, migrations, background jobs, and external dependencies are accounted for.
- [ ] The change can be rolled back or recovered from safely when necessary.

## 9. Review findings and decision

- [ ] Each finding identifies the affected location, concrete impact, and a practical next step.
- [ ] Findings distinguish blocking correctness/security risks from suggestions or preferences.
- [ ] I focused comments on actionable issues rather than restating the code or requesting unrelated refactors.
- [ ] I rechecked the final diff for missed changes and unintended side effects.

**Decision:**  
- [ ] Approve
- [ ] Request changes
- [ ] Comment / discuss

**Open questions or follow-ups:**  
<!-- Record only items that need a decision or tracking. -->
