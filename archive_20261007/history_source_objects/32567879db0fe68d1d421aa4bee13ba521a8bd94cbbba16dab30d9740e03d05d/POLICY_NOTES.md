# V8 bounded feedback policy

This is an inspired, bounded subset of a research-feedback controller. It is not the full official Dream-RSI implementation, an RL agent, an API caller, or a model-performance promotion gate.

## API and integration

```python
source = policy.import_latest(repo)
group = next(g for g in source['groups'] if g['context'] == context)
state = policy.update(None, [], group['records'])
decision = policy.propose(
    group['records'], proposals,
    {proposal_id: {'before': baseline_source, 'after': candidate_source,
                   'entrypoints': ['fit']}},
    state, capacity=3,
)
# Execute only decision['selected']; freeze the full decision and its
# policy_sha256, proposal identities, and source hashes before dependent fits.
# After authenticating the completed local results:
state = policy.update(state, group['records'], feedback_records)
```

A proposal has `id`, `family`, `context`, `created_at` and optional `parent_id`. Use the exact context `{baseline, split, seed, metric, evidence_group}` and `split_role='development'`. Completed records additionally require finite `delta`, `seconds`, `completed_at`, status and an explicit integer `round_number` for updates. `delta` means signed local score difference against the frozen context reference, never an official score. A parent must already have completed in exactly that context. All records needed to resolve parent/control identities must be supplied. Record/source authenticity is the caller's responsibility for pure APIs; `import_latest` uses the frozen v7 guards and receipts.

Only supplied finite proposals are admitted. The root researcher generates structural proposals from the observed diagnostics. The adapter does not generate Python/model code or claim that an arbitrary operation description is a new mechanism. Unknown source novelty can enter protected exploration and remains labeled unknown.

`update` tracks distinct rounds for each exact context and family. Two rounds (optionally three) without any observed positive exact parent/control difference cause a pivot. Failure/unexecuted outcomes count as uninformative research effort, never negative model scores. Positive observed differences interrupt the streak but are not called repeatable or significant. The next policy reserves two exploratory slots after a pivot, instead of one. Continuing a stalled family requires an operational source change; a new root remains available. There is no fake epsilon or automatic official-score ranking.

For seed variability, supply an explicit `repeat_group` bound to the same implementation and comparison protocol. A descriptive sample standard deviation is emitted only for at least three distinct paired seeds in the same context apart from seed. Different splits, implementations, or duplicate seeds cannot manufacture a repeat group. Without sufficient repeats, spread and mean are `null` and status is unknown. This is not a significance test. Spread is an audit diagnostic only: this adapter does not implement an RRSI noise floor or use that spread as an update threshold.

## Source critic

The critic parses Python source, starts from named entrypoints and follows directly named helper calls. It compares function operation sequences, including calls, operators and control structure. Docstrings, constants used for tuning and unreachable helper additions do not establish structural change. Syntax failures or missing entrypoints yield unknown. This bounded static analysis does not prove semantic novelty, correctness, reachability through dynamic dispatch or predictive benefit. It can conservatively miss meaningful literal changes and can count an operational refactor that is semantically equivalent. The source hashes and operation receipts make that limitation inspectable.

## Replay and command

```powershell
D:\python\python.exe -X utf8 -B work\agent_dream_20260927_v8\test_policy.py
D:\python\python.exe -X utf8 -B work\agent_dream_20260927_v8\policy.py audit
```

The CLI imports the latest v7 history, including R23/R24, authenticates its existing source/result receipts, and writes `POLICY_AUDIT.json` only in this v8 directory. Local exact contexts remain separate. CLI replay considers the recorded R23/R24 proposal menu conditioned on actual earlier observations, uses four budget slices (15%, 40%, 75%, 100% of that menu's unique dependency cost) and reservation capacities 1/2/3, and records actual selected/released IDs and evolving policy state. Costs are sums of unique observed job elapsed seconds; reservation capacity is not concurrent wall-time acceleration. When the next bundle cannot fit, the replay stops and reports its blocked cost separately; it does not claim the unused remainder was spent. Missing, failed or partial bundles remain unknown and receive no imputed score. Feedback is released only after a complete paid dependency bundle, with actual completion dates respected. Retrospective menus cannot establish the value of a novel structure that was never run. No policy improvement claim follows merely from a changed policy hash or longer budget.

The adapter allocates a finite proposal menu. The caller must enforce the separately approved admission limits (90 minutes, maximum 48 actual fits including six OOF fits), fitted-model causality, data leakage controls, scientific comparisons and rollback protection. A replay reservation is not authority to expand that budget.

## Boundary verification

Tests were written first and produced ten assertion failures because the v8 adapter did not yet exist, then passed after implementation. Additional failing assertions exposed the budget-basis and blocked-cost issues before their fixes. Eleven tests now exercise exact-context and official-score rejection, unknown outcomes, real feedback-driven selection changes, idempotent updates, empirical paired-seed spread, AST operation evidence, two-slot protection, multiple replay budgets, complete-feedback release, menu-specific costs, causal parents and input immutability. Tests use no model fits or network calls.
