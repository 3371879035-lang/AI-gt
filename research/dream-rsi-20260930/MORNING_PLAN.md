# MORNING DECISION TREE (pre-registered by the model, 2026-09-30 02:0x)
Purpose: the supervisor scripts are NOT judges -- they only (a) apply the numeric gate, (b) bookkeep, (c) restart/halt.
Scientific judgement is pre-committed below so that the morning session is execution, not improvisation.

## Invariants (never violate)
1. T2 (time=0.034711, score 96.5116) stays the official champion; nothing is submitted automatically.
2. All evidence is LOCAL (paired dev partitions). Official receipts are recorded separately and never subtracted.
3. Any candidate whose mean level shift vs the local parent exceeds 0.01 s is auto-rejected regardless of fold deltas.
4. Fold screens have failed to transfer 3/3 times (union29, union29med, A4) -> a fold pass ALONE is never sufficient.

## State -> action
S1  Iron arm passes on the TRUE strong parent (V20Y pipeline), gate 8/10+5/5, |dWMAPE| >= 1e-4
    -> build the 322-row deployment (strong Iron baseline + bagged kernel correction), freeze kit + assemble.py,
       verify byte-identical rerun, then ASK the user before submitting.
S2  Iron arm passes on the true parent but |dWMAPE| < 1e-4
    -> record as "signal too small"; do not freeze, do not submit.
S3  Only the HGB-proxy baseline pass exists (current READY.md entry)
    -> it is a pass against a WEAK proxy, not against the official Iron -> mandatory rerun on the true parent first.
S4  time_kernel passes (8/10+5/5, level<0.01s)
    -> the parent already sits at the official V-law optimum, so demand the STRICTER bar: mean delta <= -0.05 s
       AND 15/15 partitions before any submission step; otherwise log only.
S5  Nothing passes by 09:30
    -> report "0 gate passes"; keep T2; propose next families (this step needs model judgement, not the script).
S6  A family is killed by the switcher after 0 passes
    -> that only means "this parameterisation failed", not "the mechanism is dead"; the next family must be a
       DIFFERENT mechanism (correction -> new base structure -> new information), not a renamed rerun.

## Morning checklist (execute in order)
1. Read: Z:\READY.md, Z:\DASHBOARD_OVERNIGHT.md, Z:\INBOX_FOR_ASSISTANT.md, and all ledgers under Z:\research\overnight_rs + Z:\research\dream_loop.
2. For every gate=True record: verify the baseline actually used (proxy vs true parent) and the mean level shift.
3. Apply S1-S4 to decide freeze/no-freeze; report the arithmetic (deltas in seconds AND in WMAPE/score units).
4. If S5: summarise what was falsified tonight and list the next 2-3 candidate mechanisms with priors.
