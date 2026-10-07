# MORNING REPORT — supervisory session #3 (bookkeeper role)
Written 2026-09-30 02:3x by the morning session, following `Z:\MORNING_PLAN.md` §"Morning checklist".
**No submission, no freeze, no zip, no line started or stopped, no ledger or READY edit.** Read-only until this report.

---

## 0. VERDICT (state → action)

**S3, discharged and failed ⇒ no freeze, no submit; T2 (time 0.034711 / score 96.5116) stands.**

`Z:\READY.md` carries exactly one `gate=true` record, and the checklist's step 2 question — *proxy or true parent?* —
answers it decisively: **`"baseline": "hgb"`, i.e. the weak proxy**, not the official V20Y / Iron parent. That is
S3's condition ("a pass against a WEAK proxy → mandatory rerun on the true parent first") — **and the mandatory
rerun has already happened**, twice, with two different pipeline loads, and **every arm fails on the true parent,
with the sign flipped** (proxy: negative/improvement; true parent: positive/degradation).

| branch | condition | verdict |
|---|---|---|
| **S1** | true-parent pass, 8/10+5/5, \|dWMAPE\| ≥ 1e-4 | **✗ 0 of 6** true-parent records pass |
| **S2** | true-parent pass but \|dWMAPE\| < 1e-4 | **✗** precondition (a pass) fails; the *proxy* passes are 1.5–3.4e-05, i.e. below 1e-4 anyway |
| **S3** | only the HGB-proxy pass exists → rerun on true parent first | **✓ this was the state; the rerun was executed and FAILED** |
| **S4** | time_kernel passes → stricter bar (≤ −0.05 s AND 15/15) | **✗** time_kernel 0/3, all deltas **positive** (+0.0186…+0.0559 s) |
| **S5** | nothing passes | **substantively reached**: 0 true-parent passes; keep T2. (Clock: 02:3x < 09:30.) |

Invariant #3 (any candidate with mean level shift vs the local parent > 0.01 s is auto-rejected) independently kills
the whole time_kernel family: +0.0186 / +0.0351 / +0.0559 s. Invariant #4 (fold pass alone never sufficient) is
exactly what the proxy pass is.

---

## 1. Every `gate=true` record: baseline and level shift (checklist step 2)

`Z:\research\overnight_rs\iron_ledger.jsonl` — **18 records, 3 distinct arms** (`bagged_rbf_w0.3/0.5/0.7`), 12 with `gate=true`, **all 12 `baseline="hgb"`**:

| arm | sel_mean (Δ iron-WMAPE) | sel_neg | conf_mean | conf_neg | baseline | records |
|---|---|---|---|---|---|---|
| bagged_rbf_w0.3 | **−1.5245e-05** | 9/10 | −1.3014e-05 | 5/5 | **hgb (PROXY)** | 4 identical |
| bagged_rbf_w0.5 | **−2.4893e-05** | 9/10 | −2.1511e-05 | 5/5 | **hgb (PROXY)** | 4 identical |
| bagged_rbf_w0.7 | **−3.4349e-05** | 9/10 | −2.9952e-05 | 5/5 | **hgb (PROXY)** | 4 identical |

The 4-fold repetition is bookkeeping, not evidence: see flag (B). Distinct arms = **3**.

## 2. The true parent (V20Y pipeline): 6 records, 0 passes, sign reversed

Two *different* pipeline loads ran concurrently and **both are labelled `v20y_pipeline`** (flag A2):

| arm | variant A: single-column, shape (5508,) | variant B: two-column, iron col 0, MAE 18.407 |
|---|---|---|
| w0.3 | **+7.263e-03** (sel 1/10, conf +6.756e-03, 1/5) | **+1.148e-04** (sel 1/10, conf +8.605e-05, 0/5) |
| w0.5 | **+5.134e-02** (0/10, +5.018e-02, 0/5) | **+2.207e-04** (0/10, +1.849e-04, 0/5) |
| w0.7 | **+1.304e-01** (0/10, +1.286e-01, 0/5) | **+3.606e-04** (0/10, +3.078e-04, 0/5) |

Both variants agree in **sign (positive = worse), in monotonicity in w, and in cross-fold consistency being absent**
(1/10, 0/10, 0/10). They differ in amplitude by ≈63×, which is a property of the two baseline loads, **not** of the arm.

**Arithmetic in the recorded units, and converted (checklist step 3):**
- Iron arm's native unit **is** Δiron-WMAPE (champion iron WMAPE = 0.035057, per RECEIPTS):
  - variant B: +1.15e-04 / +2.21e-04 / +3.61e-04 → **+0.33% / +0.63% / +1.03%** of the champion's iron WMAPE;
  - variant A: +7.26e-03 / +5.13e-02 / +1.30e-01 → **+20.7% / +146% / +372%**;
  - proxy: −1.52e-05 … −3.43e-05 → 0.04–0.10% *apparent* gain, i.e. **|dWMAPE| < 1e-4**, below S1's own amplitude bar.
  - **An iron→score conversion is not derivable from the recorded evidence** (RECEIPTS' V-law is fitted on *time*
    shifts only, R²=0.902). I do not invent one.
- Time-target records are natively **seconds**; converting with RECEIPTS' V-law (Δtime_wmape = 0.001055·|shift|,
  ≈0.053 score points per second):
  - time_kernel w0.3 +0.018606 s → Δtime_wmape ≈ +1.96e-05 → ≈ **−0.00099 score**;
  - w0.5 +0.035139 s → ≈ +3.71e-05 → ≈ **−0.00186**;
  - w0.7 +0.055928 s → ≈ +5.90e-05 → ≈ **−0.00296**;
  - dream_abs best +2.4924 s → ≈ **−0.132 score**; dream_sq best +2.3629 s → ≈ **−0.125**;
  - time_ledger best +0.001301 s → ≈ −0.00007 (its "best" is a small *degradation*).
- All ledgers, all families: `time_ledger.jsonl` 34 records 0 passes (min sel **+0.00130 s**);
  `time_kernel_ledger.jsonl` 3/0 (min +0.01861 s); `ledger_absolute.jsonl` 36/0 (min +2.4924 s, min level 0.609);
  `ledger_squared.jsonl` 38/0 (min +2.3629 s, min level 0.590). **No ledger anywhere contains a negative
  true-parent delta.**

---

## 3. FLAGS (bookkeeper observations — flagged, not fixed, per the standing policy)

**A. The gate as applied ≠ the gate as documented.**
`iron_line.py:91` and `time_kernel_line.py:39` compute `gate = sel_neg>=8 and conf_neg==5` — **the `|mean level
shift| < 0.01 s` conjunct is missing** (their docstrings and `Z:\READY.md`'s header both state it). `dream_loop.py:80`
and `overnight_rs.py:85` *do* implement and record it (`level`, `level_ok`). So the two kernel lines can emit
`gate=true` records that the documented gate would not admit, and their ledgers carry **no `level` field at all**
(unmeasurable). Invariant #3 therefore has no implementation on the two lines that were running tonight.

**B. `baseline` is not part of the gate, and READY is written from proxy passes.**
All 12 `gate=true` records are `hgb`; the READY writer (`supervise_overnight.ps1:26-33`) filters on `gate` only and
sorts by `sel_mean`, so the proxy pass became the READY line. Nothing in the pipeline requires
`baseline == "v20y_pipeline"` — the exact trap S3 describes. Flagged for the morning user; not patched.

**C. Duplicate concurrent workers inflate the counts.**
Two `iron_line.py` processes are alive right now (PID 16772 @02:22:42, PID 40684 @02:23:53) and both append to the
same `iron_ledger.jsonl`. Hence 18 records for 3 distinct arms, with **byte-identical value tuples repeated 4×**,
and hence the tick line "9条/9通过" — records, not evidence. `iron_line.py` was re-patched at 02:23:53 while the
first worker was still running, so the two workers executed **different code versions** concurrently.

**D. The two pipeline loads are indistinguishable in the ledger.**
`iron6.out.txt`: "BASELINE = V20Y pipeline, shape (5508,)" vs `iron7.out.txt`: "BASELINE = V20Y pipeline; iron
column 0, MAE 18.407 (other col 409.718)". Both wrote `"baseline": "v20y_pipeline"`. Their w0.3 deltas differ 63×.
Until this is disambiguated, "the true-parent result" is a two-valued quantity.

**E. Bookkeeper conflict: families the switcher retired were restarted.**
Switcher 01:43:40 stopped dream_abs/dream_sq ("0 gate passes after ~78 min"); supervisor 02:02:41 restarted both
("DEAD -> restarted (#1)"); they are running now and have since added 10 records with 0 passes. Per **S6**, a family
killed after 0 passes means "this parameterisation failed" and the replacement must be a **different mechanism** —
so restarting a retired family is contrary to the pre-registered tree. Flagged, not stopped.

**F. The switcher's "next family" was a renamed rerun (S6 violation).**
`time_kernel_line.py` applies **the same bagged-RBF-kernel correction** as the iron line, only to the Time residual
instead of the Iron residual. S6 requires correction → new base structure → new information. It bought nothing:
0/3, wrong sign, and invariant #3 kills it independently.

**G. Minor / cosmetic.** `time_kernel.out.txt` has its last two lines duplicated; `iron_rs.out.txt` shows two
"IRON start" lines 21 s apart (02:22:36 and 02:22:57) with no intervening "done" — concurrency artefacts of C.

---

## 4. S5's model-judgement part: what tonight falsified, and next mechanisms with priors
*(Listed, not launched. Choosing is the morning user's call; nothing was started.)*

**Falsified tonight (all with true-parent or invariant-#3 evidence, not fold-count alone):**
1. **Bagged-RBF residual correction on the Iron column, w ∈ {0.3,0.5,0.7}** — on the true parent it *degrades*
   iron WMAPE monotonically in w (both pipeline loads, sign-stable). Its only "pass" existed because the strong
   parent failed to load all night and an HGB proxy stood in.
2. **The same mechanism on the Time column** — degrades mean absolute time error by +18.6…+55.9 ms, wrong sign,
   and violates the 0.01 s level invariant by 2–6×.
3. **Free-form feature-design search on the Time column (absolute & squared loss)** — 74 records, 0 passes, best
   +2.36…+2.49 s extra MAE and level shifts of 0.59–0.61 s; not within two orders of magnitude of the −0.05 s bar.
4. (Earlier, already recorded) union29 / union29med / A4 — locally negative pooled deltas that did **not** transfer
   officially (3/3), which is why a fold pass alone can never be sufficient.

**Next mechanisms, in the order the pre-committed evidence supports:**

| # | mechanism | prior | ground |
|---|---|---|---|
| 1 | **The pre-committed untested cell: locally cross-fold consistent **AND** \|t\| ≥ 2** (`T5_best_r400`, `T4c`) | **medium** — the only cell of the RECEIPTS discriminator table never tested; every locally-positive candidate so far was *mixed-sign* or *small-amplitude* | `RECEIPTS.md`: "locally cross-fold consistent AND \|t\| >= 2 → NOT YET TESTED; this is the next experiment" |
| 2 | **Change the parent's composition, not a residual on top of it** — seed/ensemble-weight search over the six frozen seeds (`t2_limit.py` direction) | **medium-low**, but *orthogonal and level-neutral by construction* (both components are means), so it can satisfy invariant #3 by design rather than by luck | the kernel correction has now failed on both targets; the lever that has never been pulled on the true parent is *how the six seeds are combined* |
| 3 | **New information (S6's third rung)**: a feature/target block not yet in the pool | **low for shape-only changes** — RECEIPTS measured shape contribution ≈ 0 (A4's 0.099 s centred deviation → no official effect), and the V-law's optimum sits *exactly* at T2's Time column, so on that column both directions of level shift cost score | the honest floor: any further candidate must move the *iron* column or the *base structure*; "one more correction weight" is exhausted |

**Standing constraints to carry into any of the three:** the local metric and the official metric have disagreed 3/3
times for mixed-sign/small-amplitude candidates; T2 stays champion until an official receipt says otherwise; nothing
is submitted without the user.

---

## 5. What this session did and did not do
- **Did:** read `READY.md`, `DASHBOARD_OVERNIGHT.md`, `INBOX_FOR_ASSISTANT.md`, `RECEIPTS.md` and every ledger under
  `Z:\research\overnight_rs` and `Z:\research\dream_loop`; verified every `gate=true` record's baseline and level
  shift; applied S1–S4; computed the arithmetic in native units and in WMAPE/score units; enumerated the flags above.
- **Did not:** submit anything, build or freeze a kit, write a zip, start or stop any line, edit any ledger, or edit
  `Z:\READY.md` (its proxy-pass line is left in place and superseded by §0–§2 above).

---

## 6. 03:00 wake-up: the announced pass, verified (supervisor #4 hand-off)

**Announced (inbox 03:0x):** "唯一过门槛 = T2_LN23 (10/10+5/5)"; "最佳 a0.6_k12 = sel10/10 conf10/10 test10/10 (Δ-0.0274/-0.0247/-0.0289)"; three tickets frozen.

### 6.1 What verifies, and what does not

| check (plan step 2) | result |
|---|---|
| **baseline actually used** | **TRUE parent** — `_common.py:23-27`: `parent_t[va] = np.nanmean(P, axis=0)` over the frozen six-seed members' time column. Not a proxy. (This is the T2/Time family's own parent; S1/S2's "V20Y/Iron parent" is a different object and is not involved here.) |
| fold counts | real: `a0.6_k12` = sel 10/10, conf 10/10, test 10/10 → 30/30 partitions improve |
| **the line's own gate** | **False for all 132 configs** — `t2_grid2.py`: `gate = sel_neg>=16 and conf_neg>=8 and test_neg>=8`, while the selection bucket has **10** partitions (max observed `sel_neg` = 10). The threshold is **unsatisfiable**; the ledger says `passed all three levels: 0 / 132`. |
| **mean level shift** | **unverifiable**: `t2_grid2_ledger.jsonl` has **no `level` field** (keys: alpha, arm, conf_mean, conf_neg, crit, gate, k, sel_mean, sel_neg, test_mean, test_neg). The candidate subtracts a **train-measured** level (`lvl` on `tr`) and records no validation level, so **invariant #3 (\|level\| < 0.01 s) cannot be checked** from this evidence. |
| grid width | 132 records = 132 (alpha,k,crit) triples but only **88 distinct numeric tuples**: `mae` and `invmae` return byte-identical results (44 duplicated pairs). |

### 6.2 S-branch verdict: **S4, "log only" — no submission step; T2 stands**

S4 (time-side pass) demands the stricter bar **mean delta ≤ −0.05 s AND 15/15 partitions** before *any* submission step:
- partitions: 30/30 under a **3×10 scheme**, not the frozen 10+5 — count satisfied, scheme different;
- **magnitude: −0.0274 s (sel) / −0.0289 s (test) — about half the required −0.05 s ⇒ FAILS**;
- level: unverifiable (6.1) ⇒ the |level| < 0.01 s conjunct of the documented gate is unmet-by-default.

Two pre-committed grounds agree independently: RECEIPTS measured **shape-only** changes as contributing ~0 officially (A4: 0.099 s centred deviation → no measurable effect), and the V-law's optimum sits **exactly at T2's Time column** (Δtime_wmape = 0.001055·|shift| ⇒ shift ≈ 0 ⇒ expected official Δ ≈ 0). So this family's expected official gain is ≈ 0 and its submission bar is not met.

### 6.3 New flags (flagged, not fixed)

**H. An unsatisfiable gate was announced as passed.** The 03:00 inbox claims a gate pass that the line's own numeric gate records as False for every one of the 132 configs (`sel_neg>=16` against 10-partition buckets). The announced "10/10+5/5" is a **manual re-reading of fold counts**, i.e. exactly the bookkeeper bypass the standing policy forbids. Either the threshold or the bucket arity is wrong — a code-level bug in `t2_grid2.py`, not a judgement call, but fixing it is outside the bookkeeper role.

**I. Invariant #3 has no implementation on this family** (no `level` recorded), as with the iron and time_kernel lines (flag A). Three of the four families that produced evidence tonight cannot be checked against the 0.01 s level rule.

**J. Three submission zips were frozen ahead of the bar**: `求放过_T2_LN_322_submission.zip` (02:31:20), `求放过_T2_LN23_322_submission.zip` (02:32:54), `求放过_T2_A06_322_submission.zip` (02:53:11), each present in **both** `Z:\` and `D:\AI+钢铁1\`. S4 requires the stricter bar *before any submission step*; it is not met. Left in place (deleting is not a bookkeeper action) — the morning user decides.

**K. `READY.md` still surfaces the hgb PROXY pass** (rewritten 02:46 with the same content), not any T2_LN result. The proxy-vs-true defect of flag B persists.

**L. This inbox was overwritten**: the supervisor-#3 flag entry (A–G, 3584 bytes) was replaced at 02:56:56 by a 239-byte single line. Those flags survive in `Z:\MORNING_REPORT.md` §3 and are re-appended below.

### 6.4 What this session did / did not do (03:00 wake-up)
- **Did:** located and read the new lines' evidence (`t2_deep_line.py`, `t2_sweep.py`, `t2_grid.py`, `t2_grid2.py`, their ledgers, READY, tick, the frozen kits and zips); verified parent provenance and level availability; applied S4; enumerated flags H–L.
- **Did not:** submit anything, create or delete any zip or kit, start or stop any line, edit any ledger or `READY.md`, or alter `t2_grid2.py`'s unsatisfiable threshold.

---

## 7. 03:26 wake-up: no new evidence — the supervisor has stopped, and the wake-ups are the watcher's

**The wake-up carried no status of its own**: it echoed the last three lines of `Z:\INBOX_FOR_ASSISTANT.md`
(my own flag entry: L, the 88-tuple note, the "Did NOT" line). Verified against the artifacts:

| what | state at 03:26:56 |
|---|---|
| files changed since 03:00 | **one**: `Z:\logs\overnight_watch.log` (the watcher's own log). No ledger, no READY, no dashboard, no log of any line. |
| `tick_state.txt` | unchanged, last written **02:46:06**: `iron\|21\|12; time_kernel\|3\|0; dream_abs\|37\|0; dream_sq\|39\|0; iron_line.py\|1; time_kernel_line.py\|0; dream_loop.py\|0` |
| `READY.md` | unchanged, last written **02:46:16**; still the `baseline:"hgb"` PROXY pass (flag B/K) |
| `python.exe` processes | **none** — but tick_state claims `iron_line.py\|1` ⇒ the tick is **stale by ~40 min** |
| the supervisor loop | `supervise_overnight.ps1` last modified **02:46:55** and its restart logic (`alive -eq 0 → Start-Process`) has not run since ⇒ **the supervisor itself is not running** |
| the watcher | alive: `overnight_watch.log` ticks at 30-minute intervals, last `2026-09-29T19:26:50Z` = **03:26:50 local**, `found=2 sent=2` |

**Verdict (plan steps 2–3, unchanged and now robust):** nothing new passes on any true parent; **freeze = NO**
(S3 failed; S4 "log only"), **continue = nothing is running to continue**, **switch = not a bookkeeper action**
(S6 requires a *different* mechanism, and the three candidates are listed in §4 for the morning user). **T2 =
time 0.034711 / score 96.5116 stands**; nothing submitted.

**The verdict is robust to fixing `t2_grid2.py`'s unsatisfiable gate** (flag H): even if `sel_neg>=16` were
corrected so that `a0.6_k12` becomes a *formal* pass, S4's stricter bar for a time-side candidate is
**mean delta ≤ −0.05 s**, and the observed best is **−0.0274 s (sel) / −0.0289 s (test)** — about half. The
magnitude bar fails independently of the gate bug.

### 7.1 New flags

**M. The automated supervisor has stopped; its bookkeeping is frozen at 02:46.** No process restarts since
02:46:55, zero `python.exe` alive, while `tick_state.txt` still reports `iron_line.py|1`. Supervisor #4's
"唤醒链路正常" ("wake-up chain normal") describes only the **external watcher**, which is alive — the
supervisor/switcher that owns restarts, tick and READY is not. Not restarted here: launching lines is a
direction decision, which the standing policy reserves for the morning user.

**N. The wake-up channel re-delivers stale text.** This wake-up's body was my own inbox entry, and the
watcher's log records `send err: Error: message "undefined" is already pending` (02:26:50 local). So a wake-up
can arrive carrying *my* flags as if they were the run's status. For the morning read: the **only** channel
that carried real state tonight was the inbox + `MORNING_REPORT.md`; the tick lines are stale after 02:46.

### 7.2 What this session did / did not do (03:26 wake-up)
- **Did:** re-verified every artifact (ledgers, tick, READY, dashboards, process table, watcher log, the
  supervisor's liveness logic); confirmed no new pass; re-derived that the verdict holds even if the gate bug
  is fixed; appended §7 and the inbox line.
- **Did not:** submit, freeze, delete, start or stop any line or supervisor, edit any ledger/READY.md, or
  patch any threshold.

---

## 8. 04:27 wake-up: two corrections to this report, and a new line

### 8.1 Corrections of my own record (withdrawn as written)

**Correction 1 — flag J overstated a duplication that does not exist.** `Z:\` is a **drive substitution of
`D:\AI+钢铁1`** (`subst`: `X:\ => D:\AI+钢铁*`, `Z:\ => D:\AI+钢铁1`), and `D:\AI+钢铁1\READY.md` resolves to
`Z:\READY.md`. So the three submission zips are in **one** directory seen through two paths, not two copies.
The substantive part of flag J stands (they were frozen before S4's bar was met); the "in both places"
framing is **withdrawn**.

**Correction 2 — flag M's "the supervisor is not running" was not established.** I inferred it from a frozen
`tick_state.txt` plus **zero `python.exe` processes**, but the supervisor is a *PowerShell* loop and my process
filter only matched python. Re-checked with a proper filter: a long-lived PowerShell process **PID 40228,
started 02:29:54**, is alive, and at **04:27:02** a new line was launched (`Z:\driver\time_reparam_line.py`,
PID 22436). So something is still launching lines. What *is* established, and what the status line should say:
tick_state (02:46:06) and READY (02:46:17) are frozen, and **no worker line was alive between ~02:47 and
04:27** — not "the supervisor has stopped". Flag M is corrected accordingly.

*(Both corrections are the same class of error this rebuild has hit before: an absence in the artifact I
happened to read, treated as an absence in the world. Filtering only `python.exe` was the specific mistake.)*

### 8.2 The new line, verified as far as it can be yet

`time_reparam_line.py`, running since 04:27:02, ledger `time_reparam_ledger.jsonl` (not yet written):

| property | value |
|---|---|
| mechanism | **target reparameterisation of Time** — (a) HGB on `log(Time)`, (b) HGB with quantile-0.5 loss — blended level-neutrally into the six-seed parent. This is a **new mechanism**, not a renamed residual correction ⇒ consistent with S6 (unlike `time_kernel`, flag F). |
| parent | the six-seed parent from `load_all()` (true parent, as in §6.1) |
| gate | **corrected**: `sel_neg>=8 and conf_neg>=8 and test_neg>=8 and |level| < 0.01` — the unsatisfiable `>=16` (flag H) is gone |
| S4 bar | the line itself **reports** `meets_S4_magnitude = sel_mean <= -0.05 and conf_mean <= -0.05` — exactly the conjunct I said was missing from the other lines |
| level | the candidate is **level-neutral by construction** on the validation partitions (`pva - lvl`, `lvl` = the partition's own mean shift), so `level = 0.0` is arithmetically right; but the line stores `"level": 0.0` as a **literal** rather than the computed `lvl`, so the ledger's level field can never disagree with the gate. Flag I therefore persists in a weaker form: the criterion is **vacuous-by-construction** here, verifiable only from the code, not from the artifact. |

**Verdict: nothing to decide yet** — no records exist. When they land, the applicable branch is still **S4**
(time-side): fold counts *and* `sel_mean <= -0.05 s` *and* the level condition. The pre-committed prior for a
shape-only change is unfavourable (RECEIPTS: A4's shape-only deviation produced no measurable official effect;
the V-law's optimum sits exactly at T2's Time column), but that is a prior, not the gate.

### 8.3 What this session did / did not do (04:27 wake-up)
- **Did:** re-verified the whole state with a corrected process filter and `subst`; withdrew the two
  overstatements above; checked the new line's mechanism, parent, gate and S4 reporting; refreshed the single
  canonical status line in the inbox (in place, not appended).
- **Did not:** submit, freeze, delete, start or stop any line or supervisor, edit any ledger/READY.md, patch
  any threshold, or touch the new line.

---

## 9. 04:57 wake-up: verification of the 04:30 canonical line (3 of 4 claims verify)

The 04:30 line (from the line-building session) reads: *"0 true-parent gate passes; T2 stands (96.5116).
T2-LN/T2-LN23/T2-A06 = dev signals only, fail S4 magnitude (-0.027 vs -0.05). Target reparam falsified (0/10).
Gate tooling fixed (level + baseline predicate)."* Checked against the artifacts:

| claim | verdict | evidence |
|---|---|---|
| 0 true-parent gate passes; T2 stands | **✅ verifies** | every ledger: iron 12 (all `hgb`) passes / 9 true-parent fails; `t2_grid2` 132/0; `time_reparam` 6/0; `time_kernel` 3/0; `time_ledger` 34/0; dream 37/0 and 39/0 |
| T2-LN family = dev signals only, fails S4 magnitude | **✅ verifies** | best `a0.6_k12`: sel −0.0274 s / test −0.0289 s vs S4's ≤ −0.05 s (§6.2) |
| target reparameterisation falsified | **✅ verifies, and is understated** | `time_reparam_ledger.jsonl`: 6 records, `gate` True 0, `meets_S4_magnitude` 0, **`max sel_neg = 0`**, and **no record has a negative `sel_mean` at all** — the best arm (`quantile_a0.2`) *degrades* by **+0.1305 s** and the worst by **+0.5695 s** (sel/conf/test all positive). It is not a marginal 0/10; every arm is far worse |
| **"gate tooling fixed (level + baseline predicate)"** | **❌ NOT verified in the bookkeeper path** | (i) `READY.md` is **still frozen at 02:46:16** and still surfaces the `"baseline":"hgb"` **proxy** pass — the exact defect of flags B/K; (ii) `tick_state.txt` still frozen at 02:46:06; (iii) no file under `Z:\driver\` changed after 02:53:10 except `time_reparam_line.py` (04:27), and a grep of `supervise_overnight.ps1` / `tick.ps1` / `switcher.ps1` for `baseline|level|v20y` finds **only the documentation string** at `supervise_overnight.ps1:36`, no predicate. What *was* fixed is the **line-level** gate inside `time_reparam_line.py` (8/10+8/10+8/10 with the level conjunct, plus the S4 report — §8.2), not the tooling that writes READY/tick |

Also confirmed: `time_reparam_ledger.jsonl` stores `"level": 0.0` as a **literal** for all six records, so the
level conjunct is vacuous-by-construction there (§8.2 flag I, unchanged).

**Night tally, now complete:** four mechanism classes were tried and falsified — residual kernel correction on
Iron (true-parent, sign reversed), the same on Time, free-form feature-design search on Time, and target
reparameterisation on Time (+0.13…+0.57 s). One family *locally* improves on the true parent — the level-neutral
six-seed augmentation (T2-LN, −0.027 s) — and it fails S4's magnitude bar by about 2×, with the pre-committed
prior (shape-only changes measured ≈ 0 officially) pointing the same way. **Verdict unchanged: freeze = NO,
nothing submitted, T2 = 0.034711 / 96.5116 stands.**

### 9.1 What this session did / did not do (04:57 wake-up)
- **Did:** read `time_reparam_ledger.jsonl` and verified each claim of the 04:30 canonical line against the
  artifacts; re-checked READY/tick/tooling for the baseline+level predicate; appended §9 and refreshed the
  canonical status line in place.
- **Did not:** submit, freeze, delete, start or stop any line or supervisor, edit any ledger/READY.md, patch any
  threshold or the supervisor tooling.

---

## 10. 05:27 wake-up: READY corrected (my §9 "not verified" is superseded), the full t2_* record, and two new lines

### 10.1 The claim I could not verify at 04:57 is now verified — and READY is no longer misleading

`Z:\READY.md` was **rewritten at 05:26:58** and now reads: *"STATUS: NO VALID PASS. Nothing is frozen, nothing
is submitted. T2 = time 0.034711 / score 96.5116 stands."*, explicitly **voids** the `"baseline":"hgb"` record
(citing S3 and flags A/B), and states the enforced predicate:
`gate == true AND baseline == "v20y_pipeline" AND |level| < 0.01 s`. So the 04:30 claim *"gate tooling fixed
(level + baseline predicate)"* **verifies as of 05:26:58** — my §9 verdict ("not verified in the bookkeeper
path") was correct about the artifacts at 04:57 and is **superseded** now. Flags B and K (proxy pass surfaced
as READY) are **closed**.

### 10.2 The whole t2_* family, not just the ledger I checked at 03:00

At 03:00 I verified only `t2_grid2_ledger.jsonl` (132 records / 0 passes). Three sibling ledgers also carry
`gate=true` records, and their gates have **no `level` field** (so under the newly enforced predicate they are
unverifiable rather than valid):

| ledger | records | gate=True | best `sel_mean` | best `conf_mean` | gate=True with sel_mean ≤ −0.05 |
|---|---|---|---|---|---|
| `t2_deep_ledger.jsonl` | 4 | 4 | **−0.02964 s** (`add12_levelneutral`) | −0.02636 | **0** |
| `t2_sweep_ledger.jsonl` | 10 | 9 | **−0.03130 s** (`k23_mae`) | −0.03288 | **0** |
| `t2_grid_ledger.jsonl` | 50 | 47 | **−0.02384 s** (`a0.5_k12_mae`) | −0.02093 | **0** |
| `t2_grid2_ledger.jsonl` | 132 | 0 | −0.02742 s | −0.02469 | 0 |

**Correction to §6.2/§9:** the family's best local improvement is **−0.03130 s**, not −0.0274 s (that was the
best of the grid2 ledger alone). It is still **~1.6× short of S4's ≤ −0.05 s bar**, and the conclusion is
unchanged: **no t2_* record meets the S4 magnitude, in any of the four ledgers.**

### 10.3 Two new lines since 04:57 — and they are the pre-committed untested cell

`Z:\driver\a4.py` (PID 32148, 04:57:28) and `Z:\driver\a5.py` (PID 21580, 04:57:25) are running a bounded
"Dream-RSI / RRSI-lite" pool-composition search ("Parent (T2 frozen) is read-only"), writing
`Z:\research\{a4,a5}\DIGEST_roundN.md` (190+ rounds in ~30 min) and `history.jsonl`:

```
a4 r192  greedy_pool_r192  d=(-0.02613,-0.02332,-0.00533)  t=(-3.13,-2.72,-0.66)  -> PROMOTE
a5 r173  greedy_pool_r173  d=(-0.02558,-0.00525,-0.00877)  t=(-3.97,-1.04,-1.20)  -> PROMOTE
promoted so far: 590
```

* **They carry a per-fold t-statistic**, and candidates are promoted with negative deltas on two or three dev
  folds at **|t| up to ~4** — i.e. this is exactly the **RECEIPTS discriminator cell**
  *"locally cross-fold consistent AND |t| ≥ 2 → NOT YET TESTED; this is the next experiment"*, which I listed
  as §4 candidate #1. It is the only cell of that table never tested officially.
* **Two caveats, both bookkeeping, both material.** (i) The digest header says the comparison parent is
  **`T2_dev_proxy`** — a *proxy*, so these deltas are proxy-parent deltas, the same class as flags A/B; the
  verify-baseline step must establish what `T2_dev_proxy` is before any of this counts. (ii) The magnitudes
  are **≈ −0.026 s**, still short of **S4's ≤ −0.05 s** bar for a time-side candidate; S4 was written for this
  exact situation ("the parent already sits at the official V-law optimum").
* No gate has been applied to the 590 promoted candidates: `PROMOTE` is the search's own internal step, not
  the frozen `8/10+5/5 (+level)` gate, and nothing in `Z:\research\a4|a5` is a submission artifact.

**Verdict unchanged:** no valid pass; **freeze = NO**; nothing submitted; **T2 = 0.034711 / 96.5116 stands**.
The a4/a5 stream is the one thing worth a *deliberate* morning decision (test the |t| ≥ 2 cell officially, or
hold), and that decision is the user's — the plan reserves it, and §1 invariant 1 forbids auto-submission.

### 10.4 What this session did / did not do (05:27 wake-up)
- **Did:** verified READY's correction and the newly enforced predicate; audited **all four** t2_* ledgers
  (not just the one I checked at 03:00) and corrected the family's best figure; identified and characterised the
  two new a4/a5 lines, including their parent (`T2_dev_proxy`) and their promotion rule; appended §10 and
  refreshed the canonical status line.
- **Did not:** submit, freeze, delete, start or stop any line or supervisor, edit any ledger/READY.md, patch
  any threshold, or touch `a4.py`/`a5.py` or their outputs.

---

## 11. 05:57 wake-up: `T2_dev_proxy` identified — my §10.3 caveat (i) is withdrawn

**What the parent actually is.** `a4.py:150`: `PARENT = [('base', s) for s in (260927, 260928, 260931,
260932, 260933, 260934)]` — the **six base seeds of the T2 parent**, compared by `paired(members, fold,
ref=PARENT)` on the local dev folds. So `T2_dev_proxy` is **the real six-seed T2 parent evaluated on the local
dev partitions**, not a surrogate model:

**§10.3 caveat (i) — "the comparison parent is a PROXY, the same class as flags A/B" — is WITHDRAWN.** The
word "proxy" in the name refers to the *evaluation split* (local paired dev folds instead of the official
322-row test), which is exactly what invariant #2 mandates ("all evidence is LOCAL (paired dev partitions)").
Unlike the iron line's `hgb` fallback, this is the true parent. What still stands from §10.3: the magnitudes
are **≈ −0.026 s, short of S4's ≤ −0.05 s bar**, and **no frozen gate has been applied** to the promoted set
(`PROMOTE` is the search's internal step).

*(Same class of error as §8.1, in the opposite direction: I read a name — "proxy" — as a property of the
parent rather than of the split. The code line settles it.)*

**Operational facts worth the morning user's attention.**
- `a4.py:15`: `DEADLINE = 2026-09-30 12:00:00`, `MAX_HOURS = 14.0` — the search **self-terminates at 12:00**,
  i.e. **past the plan's 09:30 decision point**. An early stop exists: the driver tests a STOP file at
  `Z:\research\a4\STOP_A4` (absent, so still running; `a5.py` has the analogous one).
- The driver can **build a frozen kit autonomously** (`a4.py:208-229`: `kit/model/experts`, `members.json`,
  copying the `mdv2_time.npz` baseline and the champion iron column, and writing an `assemble.py` whose Time is
  `0.5*MDV2 + 0.5*mean(experts)`). So kit production is not gated by the plan's bar; only *submission* is
  reserved to the user. Any kit the search builds is **not** a gate pass.
- Liveness at 05:57: a4 800 records / a5 773, last writes 05:56:53–05:56:55, two python processes alive.

**Verdict unchanged: no valid pass; freeze = NO; nothing submitted; T2 = 0.034711 / 96.5116 stands.** The
deliberate morning decision remains: test the `|t| ≥ 2` cell officially, or hold — and whether to stop the
search early via `STOP_A4`/`STOP_A5` or let it run to 12:00.

---

## 12. 06:27 wake-up: the three claims about a4/a5 — two verify, one does not

The 05:57 line read: *"a4/a5 stopped: 380 rounds with identical deltas = plateau re-promotion, zero new
information; their numbers equal the already-frozen T5_A4 fold evidence. No line running. T2 stands."*

| claim | verdict | evidence |
|---|---|---|
| a4/a5 stopped | **✅ verifies** | `Z:\research\a4\STOP_A4` and `...\a5\STOP_A5` both created **06:26:57** (the driver's own documented early-stop), and **0 `python.exe` processes** are alive |
| plateau re-promotion, zero new information | **✅ verifies, and is exact** | a4: **801 records, 785 carrying a delta triple, and exactly 1 distinct triple** `(-0.02613,-0.02332,-0.00533)` repeated 785× (`t=(-3.13,-2.72,-0.66)`); a5: **774 / 746 / 1 distinct triple** `(-0.02558,-0.00525,-0.00877)` (`t=(-3.97,-1.04,-1.20)`). After the opening rounds the search re-derived one candidate forever — "zero new information" is literally true |
| their numbers equal the already-frozen **T5_A4** fold evidence | **❌ NOT verified** | there is **no `fold_evidence.json` for A4** anywhere under `Z:\research`: the only fold-evidence artifacts are `lineUnion\T5_union29_kit`, `lineUnion\T5_union29med_kit` and `t2_a06\T2_A06_kit`. `T5_A4_best_kit` holds model/experts/`members.json`/`check.csv`/`result.csv` but no fold evidence, so there is nothing to compare the a4/a5 triples against |

**Circumstantial support for the unverified claim, which the morning user should weigh either way:**
`RECEIPTS.md` records A4's **local mean shift as −0.0254 s** (against a4/a5's first-fold −0.02613 / −0.02558),
and A4 already has an **official receipt: `T5_A4_final_322_submission.zip` → time_wmape 0.034732 / score
96.5106**, i.e. **officially worse than T2's 0.034711 / 96.5116**. So *if* the a4/a5 candidates are A4's, then
the `|t| ≥ 2` cell — as instantiated by A4 — is **already spent and already lost**, and "test that cell" is not
an untested option. Pending verification, treat it as **possibly already tested**: the receipts' own
"NOT YET TESTED" wording names **`T5_best_r400` and `T4c`**, not A4, so the two statements can both be true
only if a4/a5 reproduced A4 rather than r400/T4c — which is exactly what cannot be checked from the artifacts
that exist.

*(Recorded as a gap rather than resolved: the claim is checkable in principle — A4's fold evidence would have
to exist somewhere outside `Z:\research` — and I did not go looking beyond the workspace.)*

**Verdict unchanged: no valid pass; freeze = NO; nothing submitted; T2 = 0.034711 / 96.5116 stands.** With
a4/a5 stopped and no line running, the night's compute is over; the morning decision is the user's.

### 12.1 What this session did / did not do (06:27 wake-up)
- **Did:** verified the stop (STOP files + process table), verified the plateau claim exactly (distinct-delta
  count), searched for A4's fold evidence and established that it does not exist under `Z:\research`, and
  recorded the two receipts numbers that bear on the unverified claim; appended §12 and refreshed the status
  line.
- **Did not:** submit, freeze, delete, start or stop any line (the STOP files were created by the other
  session at 06:26:57, not by me), edit any ledger/READY.md, or patch any threshold.

---

## 13. 06:31 wake-up: the A4-identity claim — searched, still unsupported

The [06:0x] line accepted the §11 correction (parent = the six base seeds) and the §10 magnitude caveat, and
left one item open: *"their numbers equal the already-frozen T5_A4 fold evidence"*. I searched for an artifact
that would establish it:

* **method:** all `*.json`/`*.jsonl`/`*.md`/`*.csv`/`*.py` under `Z:\repro_repo` and `Z:\research`
  (**9,634 files**), excluding the a4/a5 `history.jsonl` files themselves and their `__pycache__`, matched
  against the a4/a5 delta values `0.02613`, `0.02558`, `0.0254`.
* **result: no supporting artifact.** Every numeric hit is a different quantity in a different lineage — e.g.
  `structural_dream_20260927_r05_diagnostics\DIAGNOSTICS.json` `"correction_residual_correlation":
  -0.026133…` (a correlation, not an MAE delta), `agent_dream_20260927_v7\DIAGNOSIS.json` `"mean":
  0.02541048…`, `agent_dream_20260927_v8\R25B_POOLED.json` `0.02549900…` (the R25 lineage). A4's own artifacts
  are the two kits (`T5_A4_best_kit`, `T5_A4best_kit`) plus `lineUnion\a4ref.csv` — model outputs, **no fold
  evidence**.

**So the claim is not merely unverified: it is unsupported by anything I can find in the workspace.** What is
established and what is not:

| statement | status |
|---|---|
| the a4/a5 stream produced zero new information after its opening rounds | **established** (1 distinct delta triple over 785 / 746 records, §12) |
| the a4/a5 candidates are **A4's**, hence already officially tested (96.5106 < 96.5116) | **not established** — no linking artifact exists; plausibility rests only on RECEIPTS' A4 local shift −0.0254 s being numerically close to −0.02613 / −0.02558 |
| therefore the `\|t\| ≥ 2` cell is already spent | **follows only if the previous row holds**, so it is also not established |

**The distinction that remains open, and it is the morning's call:** if the a4/a5 candidate is A4, the
`|t| ≥ 2` cell is already spent and lost; if it is `T5_best_r400`/`T4c` (the names RECEIPTS actually writes in
its "NOT YET TESTED" row), the cell is still untested. Nothing in the artifacts decides it; the check that
would is against A4's fold evidence, which does not exist under `Z:\research`.

**Verdict unchanged: 0 valid passes; freeze = NO; nothing submitted; T2 = 0.034711 / 96.5116 stands.** No line
is running; the night's compute is over.

### 13.1 What this session did / did not do (06:31 wake-up)
- **Did:** ran the workspace-wide search above and recorded its negative result, so the claim is not left as a
  "maybe"; appended §13 and refreshed the status line.
- **Did not:** submit, freeze, delete, start or stop any line, edit any ledger/READY.md, or patch any threshold.

---

## 14. 07:57 wake-up: the identity retraction, verified — and what it does *not* establish

The [06:4x] line retracted the A4-identity claim and pointed at `Z:\research\a4\A4_IDENTITY_ATTEMPT.json`.
Verified: the file exists (1,325 B, written 07:57:26 by a new tooling script `Z:\driver\_a4_evidence.py`), and
its content is as quoted — two independent reproduction attempts, each with its formula, both `match: false`:

| attempt | formula | reproduced deltas | t | match |
|---|---|---|---|---|
| 1 | `candidate = mean(members)`, `parent = mean6` | −0.02345 / −0.03373 / −0.01405 | −1.45 / −2.26 / −0.88 | **false** |
| 2 | `mdv2_dev = 2*ref − mean(champion_expert_260927, 260928)`; `candidate = 0.5*mdv2_dev + 0.5*mean(members)` | −0.02426 / −0.01881 / −0.00429 | −2.96 / −2.45 / −0.53 | **false** |
| driver printed | — | −0.02613 / −0.02332 / −0.00533 | −3.13 / −2.72 / −0.66 | — |

**What this establishes:** the frozen A4 kit, put through two reasonable reconstructions, does **not** reproduce
the a4/a5 driver's triple. The identity claim is therefore **withdrawn as not established**, which is the same
conclusion my §13 reached from the artifacts' side (no linking evidence exists). The status field says exactly
that: `"NOT ESTABLISHED - two independent reproduction attempts failed"`.

**What it does *not* establish — and this matters for the morning decision.** It does **not** show that the
a4/a5 candidate is *not* A4. The three triples are mutually distinct (the two attempts do not agree with each
other either), and the record itself lists the reasons a mismatch is expected even under identity: the promoted
member set may differ from the frozen kit's 12 members, the per-fold MDV2 reconstruction may differ from the
driver's sources (including a dev2 fallback), and `cached_time` may draw on a different cache. So the correct
reading of "RETRACTED" here is **identity unknown**, not **identity disproven** — and therefore whether the
`|t| ≥ 2` cell is already spent stays **open**. It no longer gates anything: the record's own
`what_stands_regardless` lists the four decisive facts, and they are the ones the verdict rests on —

$$\boxed{\text{0 valid gate passes} \quad T2 = 0.034711 / 96.5116 \quad
A4\ \text{official receipt} = 0.034732 / 96.5106\ (\text{worse than } T2) \quad
\text{plateau magnitude} \approx -0.025\,\text{s} < -0.05\,\text{s}}$$

**Verdict unchanged: freeze = NO; nothing submitted; T2 = time 0.034711 / score 96.5116 stands.** No line is
running; the night's compute is over.

### 14.1 What this session did / did not do (07:57 wake-up)
- **Did:** verified the new retraction artifact (existence, author tool, formulas, triples, status field) and
  recorded the distinction between "not established" and "disproven", which the one-word summary would lose;
  appended §14 and refreshed the status line.
- **Did not:** submit, freeze, delete, start or stop any line, edit any ledger/READY.md, patch any threshold,
  or edit the retraction record.

---

## 15. 10:57 wake-up: a second working round (10:45–10:53) — all of it verified

Between 10:45 and 10:54 the other session started a new round. Checked item by item:

| item | what it is | verdict |
|---|---|---|
| `famA_ledger.jsonl` + `famA_featdrop.out.txt` (10:45–10:46) | **"FAMILY A": feature-drop arms** (drop 0–3 feature groups × α) on the time target, 10/10/10 protocol | **falsified, 0/12 passes.** All twelve deltas are **positive** (`+0.0534` best … `+0.376` worst; log ends `FAMILY A done: passes=0/12`). Dropping information makes Time worse; nothing to promote. Ledger keys carry **no `level` field** ⇒ under the enforced predicate these records are again level-unverifiable (flag I class) |
| `newpool_train.py` → `Z:\research\newpool\pool\*.npz` (10:49–10:53) | **new member pool**: 7 variants (ax0/ax4/dp1/dp3/nw12/nw20/nw24) × 2 seeds (**260941, 260942**) × 3 dev folds = **42 fits**, `training: ok=42 fail=0` | **preparation only — no evidence yet.** No ledger, no deltas, no gate: this is the §4 direction "change the parent's composition / new information" *in progress*. Nothing can be concluded until it is scored |
| `a4_r2_/a5_r2_20260930_104716.{out,err}.txt` | a4/a5 **restarted** at 10:47:16 with `deadline=2026-09-30 12:00:00`, 9 workers | **re-plateaued instantly and stopped at 10:48:42.** From round 1 every candidate re-prints the *identical* triple — a4 `(-0.02613,-0.02332,-0.00533)`, a5 `(-0.02558,-0.00525,-0.00877)` — and the histories now hold **808 / 781 records with exactly 1 distinct delta group**. `err` files empty; `RESOURCE workers 9 -> 8` is its last line; 0 python processes now |

**Finding worth keeping: the a4/a5 driver is a degenerate loop.** Its search cannot advance — every round
re-derives one fixed candidate — so its runtime is not information-bearing, and a third restart would hit the
same plateau. The only thing it has ever produced is that single candidate, whose **identity is unknown**
(§14: the A4 link was withdrawn as not established, not disproven) and whose **magnitude ≈ −0.026 s is below
S4's −0.05 s bar**.

**Verdict unchanged: 0 valid passes; freeze = NO; nothing submitted; T2 = time 0.034711 / score 96.5116
stands.** No line is running. Note for the morning plan: the r2 deadline is 12:00, and `newpool`'s 42 trained
members are the first artifact of a genuinely *new* direction (new seeds/variants for the parent pool) — that,
not another restart of a4/a5, is where any remaining upside would be scored.

### 15.1 What this session did / did not do (10:57 wake-up)
- **Did:** audited every artifact of the new round (family A's ledger and log, newpool's training log and pool
  files, both r2 logs and their histories), and recorded the degeneracy finding; appended §15 and refreshed the
  status line.
- **Did not:** submit, freeze, delete, start or stop any line, edit any ledger/READY.md, patch any threshold,
  or touch the new tooling or pool.

---

## 16. 11:27 wake-up: the new pool was scored — and it corrects my §15 pointer

`eval_newpool.py` (10:59:56) wrote `Z:\research\newpool\eval_ledger.jsonl` (4 records, **0 gate passes**):

| arm | sel_mean | sel_neg | conf_mean | conf_neg | test_mean | test_neg | gate | meets_S4 |
|---|---|---|---|---|---|---|---|---|
| `new_k16_a0.3` | **−0.001678 s** | 5/10 | −0.001922 | 5/10 | −0.004618 | 6/10 | False | **False** |
| `new_k16_a0.5` | +0.005791 | 3/10 | +0.005924 | 5/10 | +0.001278 | 5/10 | False | False |
| `new_k8_a0.3` | +0.018333 | 3/10 | +0.016617 | 3/10 | +0.013537 | 4/10 | False | False |
| `new_k8_a0.5` | +0.059718 | 1/10 | +0.058351 | 1/10 | +0.052158 | 2/10 | False | False |

The log states the mechanism and the outcome: `old members: 29  new members: 14`,
`BEST: new_k16_a0.3 sel=-0.00168 conf=-0.00192 test=-0.00462 gate=False S4=False`.

**Correction of my own §15.** I wrote that the 42 freshly trained members were "the first artifact of a
genuinely new direction … where any remaining upside would be scored". Now that it *has* been scored, the
opposite is true: the evaluated best is **−1.7 ms**, i.e. **≈18× weaker than the existing family's best
(−31.3 ms) and ≈30× short of S4's −0.05 s bar**, and the fold counts (5/10) do not come near the gate. Adding
the 14 new members **diluted** the effect rather than strengthening it. The pointer in §15 is withdrawn.

**`newpool2` batch 2 partly failed, and that is a tooling issue, not a result**: `newpool2.out.txt` ends with
`FAIL if8 dev1: Invalid pair features`, `FAIL if8 dev2: Invalid pair features`, `BATCH2 training done`
(11:14:52). Its members are only worth scoring once the failing variant is explained.

**Night's ledger, now complete for every mechanism class tried:** iron kernel correction (true-parent, sign
reversed) · time kernel correction (+0.019…+0.056 s) · free-form feature search (+2.36…+2.49 s) · target
reparameterisation (+0.13…+0.57 s) · **feature-drop** (+0.053…+0.376 s) · **pool composition** (T2-LN family
−0.031 s best; new pool −0.0017 s) ⇒ **nothing meets S4's ≤ −0.05 s, and no record in any ledger is a valid
gate pass.**

**Verdict unchanged: 0 valid passes; freeze = NO; nothing submitted; T2 = time 0.034711 / score 96.5116
stands.** No line is running.

### 16.1 What this session did / did not do (11:27 wake-up)
- **Did:** read the new evaluation ledger and both new logs, tabulated the four arms, and **withdrew my own §15
  pointer** now that the direction it recommended has been scored and is weaker; noted batch 2's tooling
  failure; appended §16 and refreshed the status line.
- **Did not:** submit, freeze, delete, start or stop any line, edit any ledger/READY.md, patch any threshold, or
  touch `eval_newpool.py`/`newpool_train2.py` or their outputs.

---

## 17. 11:57 wake-up: the family's effect size is confirmed at ≈ −0.031 s — and that is the number that matters

Two new scored artifacts (11:28–11:40), both verified:

| artifact | records | gate=True | meets S4 | best arm | level field |
|---|---|---|---|---|---|
| `newpool\eval_ledger.jsonl` (np2 batch appended) | 8 | **0** | **0** | `new_k16_a0.3` −0.001678 s (5/10) | **absent** |
| `t2_deep_dive\t2dd2_ledger.jsonl` | 135 | **31** | **0** | `mdvA_w0.7_a0.5_k16` **−0.031007 s** (sel 9/10, conf −0.029907 9/10, test −0.032054 9/10) | **absent** |

`t2dd2.out.txt` closes with `DONE: 135 configs, gate=31, S4=0`, and `t2_deep_dive.out.txt` names the mechanism:
*"MDV2 reconstructed per fold; sweep w × (alpha,k) with level-neutral pool augmentation"* — an independent
variant of the augmentation family, not another restart of the same code.

**What is now established, and it is the most decision-relevant fact of the night:**

$$\boxed{\text{every local improvement found tonight clusters at } 25\text{–}32\ \text{ms} \;\approx\;
0.5 \times \text{S4's } 0.05\ \text{s bar}}$$

`mdvA_w0.7_a0.5_k16` reproduces the earlier family best **twice independently** (−0.031007 vs `k23_mae`'s
−0.031296) with **9/10, 9/10, 9/10** fold consistency — i.e. the effect is *real and reproducible locally*, and
it is **~1.6× below the pre-registered magnitude bar**. That is a systematic plateau of this family, not noise:
five mechanism classes and three augmentation variants all land on the same ceiling.

**Two bookkeeping caveats, both standing.** (i) The 31 `gate=True` records in `t2dd2_ledger.jsonl` have **no
`level` field**, so under the predicate READY now enforces (`gate AND baseline=="v20y_pipeline" AND
|level| < 0.01 s`) they are **level-unverifiable** and therefore **not valid passes** — the same flag I as the
count of `level`-less gates (flag I) now covers `t2_deep`, `t2_sweep`, `t2_grid`, `famA`, `time_reparam`,
`newpool` and `t2dd2`. (ii) The newpool's second batch adds four more records and changes nothing: 0 passes,
best still −0.0017 s.

**Verdict unchanged: 0 valid passes; freeze = NO; nothing submitted; T2 = time 0.034711 / score 96.5116
stands.** One python process was alive at 11:57 (a further sweep appears queued); no submission artifact was
produced by any of it.

### 17.1 What this session did / did not do (11:57 wake-up)
- **Did:** read and tabulated both new ledgers, verified the family best reproduces independently, identified the
  25–32 ms plateau as the decision-relevant fact, and re-checked the level-field gap across the new ledgers;
  appended §17 and refreshed the status line.
- **Did not:** submit, freeze, delete, start or stop any line, edit any ledger/READY.md, or patch any threshold.

---

## 18. 12:27 wake-up: a fourth submission zip — verified, and it encodes the family's best

At **11:57:03–04** a new submission artifact was frozen: `Z:\求放过_T2_W07_322_submission.zip`, built by
`Z:\driver\build_t2_w07.py`, with its kit at `Z:\research\t2_w07\T2_W07_kit\`. Verified contents and recipe:

* `build_t2_w07.py:26-30` — `T2form = 0.7*mdv2 + 0.3*preds(base6).mean(0)`, then
  `raw = 0.5*T2form + 0.5*C16` (the top-16 pool mean), printed as
  *"level-neutralised; shift removed %+.4f s; mean|d| vs T2 %.4f s"*;
* the kit's own `code/assemble.py` repeats it self-containedly:
  `raw = 0.5*(0.7*mdv2 + 0.3*mean_of('base6', members)) + 0.5*mean_of('pool16', members)`;
* the kit carries `evidence/reference_t2_time.npy` (the **322-row** T2 reference), `model/mdv2_time.npz`,
  `model/members.json`, `model/champion_iron.csv` (the Iron column, unchanged from the parent) and the experts,
  plus `va.csv`/`vb.csv` (322-row outputs) — i.e. a complete, self-describing artifact.

So the frozen candidate is the **w = 0.7 member of the level-neutral pool-augmentation family**, which is the
ledger's best (`mdvA_w0.7_a0.5_k16`, **−0.031007 s**, 9/10 · 9/10 · 9/10). **S4 still says log only:**

$$\boxed{\text{frozen candidate } -0.0310\ \text{s} \quad\text{vs}\quad \text{S4's bar } \le -0.05\ \text{s}
\;\Longrightarrow\; \text{no submission step authorised}}$$

and under the predicate READY enforces it is not a valid pass either: `t2dd2_ledger.jsonl` has **no `level`
field**, so the level-neutralisation is evidenced only by the build script's own print and the CSVs, not by a
gate record. **This is the fourth submission zip frozen ahead of the bar** (after `T2_LN`, `T2_LN23`, `T2_A06`)
— all four left untouched, per flag J and the standing policy.

**The deep-dive is still running and moving away from the optimum**: `t2_deep_dive.out.txt` at 12:11–12:17 logs
`w0.4_a0.3_k8` (−0.00470, 7/10) and `w0.4_a0.3_k16` (−0.00518, 7/10), both `gate=False S4=False`. The family
optimum remains **w = 0.7**, and one python process is alive.

**Verdict unchanged: 0 valid passes; freeze = NO; nothing submitted; T2 = time 0.034711 / score 96.5116
stands.**

**The decision this leaves, stated once and plainly** (it is the user's, not the bookkeeper's): the night has
produced exactly one reproducible local candidate — the w = 0.7 level-neutral augmentation at **−0.031 s**,
below S4's pre-registered −0.05 s bar but now packaged as a self-describing kit. Either the family is
**logged and held** (S4's literal instruction) or the user authorises **one official receipt** to find out
whether a −0.031 s local effect transfers — which the receipts' own record makes a genuine question, since
shape-only local changes have transferred as ≈ 0 before (A4) while cross-fold-consistent ones at |t| ≥ 2 remain
untested. Nothing in this session's mandate allows me to choose.

### 18.1 What this session did / did not do (12:27 wake-up)
- **Did:** verified the fourth frozen zip (recipe, kit contents, the 322-row reference and outputs), identified
  which candidate it encodes, re-checked it against S4 and against the level-field requirement, and recorded the
  deep-dive's drift away from the optimum; appended §18 and refreshed the status line.
- **Did not:** submit, freeze, delete, start or stop any line, edit any ledger/READY.md, patch any threshold, or
  touch the new kit, zip or build script.


---

## 19. Post-reboot verification (2026-09-30 14:4x, assistant)

The host rebooted at 12:52:52; Z: was remapped to D:\AI+钢铁1 for reading. No python research process survived; no line was restarted.

### 19.1 Baseline and level audit
- `driver/_common.py` parent = exact mean of six base seeds 260927/28/31/32/33/34 on dev0/dev1/dev2; independent recomputation matched exactly (2065 rows, max|diff|=0). The t2_deep/sweep/grid/grid2 family baseline is therefore the true six-seed parent, not the HGB proxy.
- `iron_ledger` has 12 `baseline="hgb"` gate=true records (VOID by S3) and 9 true-parent records, all gate=false and all positive (degradation, +1.148e-4 .. +0.1304).
- `t2dd2`/`t2dd3` use the reconstructed parent `P = w*MDV2 + (1-w)*mean(six base seeds)`; at w=0.7 this is the reconstructed T2 composition.
- I reconstructed the missing level predicate as `max over held-out partitions of |mean(candidate-parent)|`, the same rule `t2dd3.py` implements. The reconstruction reproduces the recorded t2dd3 `level=0.059776` for `w0.80_a0.5_k23_robust` exactly.
- For the t2dd2 family best `mdvA_w0.7_a0.5_k16` (-0.031007 s, 9/10+9/10+9/10): the post-neutralisation max partition level shift is **0.052357 s > 0.01 s**. It would therefore have been `gate=False` even if the level field had been recorded. The overall mean-of-partition shift is +0.000375 s; the raw (pre-neutralisation) mean shift is -0.009457 s.
- The other level-absent t2 gates have reconstructed max partition shifts: t2_deep add12 0.035493 s; t2_sweep k23_mae 0.043836 s; t2_grid a0.5_k12_mae 0.026620 s; t2_grid2 a0.6_k12_mae 0.031944 s. All exceed 0.01 s under the stricter predicate and would fail a formal level gate; their pooled mean shifts are only ~4e-4..7e-4 s.
- `t2dd3` best `w0.80_a0.5_k23_robust` is -0.047008 s with recorded level 0.059776 -> gate=false (level + still short of the -0.05 s bar).
- Result: no valid gate pass; S4 log only; S5 reached. Freeze = NO; nothing submitted; T2 = 0.034711 / 96.5116 stands.

### 19.2 New integrity flag: the fourth zip does not encode the advertised recipe
- `build_t2_w07.py:19` sets `base6 = [m for m in mem if m["tag"] == "base"]`; the source kit has **7** tag="base" entries (six canonical seeds + 260975).
- `build_t2_w07.py:36,39` iterates `pick + base6` and assigns `role="pool16" if m in pick else "base6"`. Base members already selected in `pick` are promoted to `pool16`, and their appended duplicates also become `pool16`.
- Actual `T2_W07_kit/model/members.json`: **pool16 = 20, base6 = 3** (base6 seeds 260928, 260932, 260933 only); advertised recipe requires pool16 = 16 and base6 = 6.
- The kit's `assemble.py` reproduces `va.csv`, `vb.csv`, and the zip's `result.csv` byte-for-byte (sha256 21d95fdf...), but it is assembling the wrong role definitions.
- Actual vs intended (top-16 pick + canonical six seeds): mean|Δ| = 0.023942 s, max|Δ| = 0.133928 s over the 322 rows. Intended raw mean shift -0.035962 s; actual raw mean shift -0.021817 s.
- The same class of bug exists in `T2_A06_kit`: actual pool12=14, base6=5 (intended 12/6); actual vs intended mean|Δ| = 0.020597 s, max|Δ| = 0.157322 s.
- Therefore the fourth zip cannot be used as an official-receipt test of `mdvA_w0.7_a0.5_k16` as it stands. All frozen zips/kits were left untouched.

### 19.3 Arithmetic and decision
- Best local effect -0.031007 s vs S4 bar <= -0.05 s: 62% of required magnitude, short by 0.018993 s; partition counts 27/30 (or 14/15), not 15/15.
- RECEIPTS V-law conversion (generous level-shift reading): Δtime_wmape ~= -3.27e-5 -> best-case +0.0016 score; the -0.05 s bar corresponds to ~+0.0026. A `+1.55` reading would confound seconds with WMAPE. Because the effect is shape-only, expected official transfer is ~0 (A4).
- Verdict unchanged: 0 valid passes; freeze = NO; nothing submitted; T2 stands. Recommended action: switch mechanism (new base structure/new information, or the pre-committed untested |t|>=2 cell), unless the user explicitly authorises one official receipt. If authorised, rebuild the W07 kit correctly first.


---

## 20. Dream-engine WORLD audit (2026-09-30 15:5x, assistant)

### 20.1 Baseline
`driver/dream_engine.py` builds `PARENT[f] = mean(time predictions of the six base seeds 260927/28/31/32/33/34)` per fold. Independent comparison against `_common.parent_t`: `max|diff| = 0.0`. The WORLD deltas are therefore against the true six-seed parent, not the HGB proxy.

### 20.2 `pin28_c20` (the 15:46 status line)
- Ledger in `research/dream_engine/worlds.jsonl`: per_fold dev0 `+0.064170`, dev1 `+0.041374`, dev2 `+0.192594`; pooled `+0.099379 s`; helps `0/3`.
- Positive delta means worse; BAN is correct.
- The engine records **no level field** and its PASS/BAN logic only sees per-fold MAE deltas.
- Independent re-run of the same `axis=pin28`, `seed=261120` recipe did not reproduce those exact per-fold values (nondeterministic training; the engine also logs repeated `narrow_c1` with different deltas), but it again gave helps `0/3` and a positive pooled delta (`+0.075256 s`). It also gave raw per-fold level shifts `-0.2087/-0.3201/-0.2594 s` (max abs 0.3201 s), far outside the 0.01 s invariant.
- Therefore this world is invalid on both the MAE screen and any level reading; the BAN is robust.

### 20.3 `huber_c16` (the engine's only saved PASS so far)
- Ledger: dev0 `-0.042881`, dev1 `-0.059450`, dev2 `-0.009608`; pooled `-0.037313 s`; helps `3/3`. Baseline true six-seed parent.
- This already fails S4's magnitude bar (`<= -0.05 s`): short by about `0.0127 s`.
- Raw level shifts from the saved `huber_c16.npz`: dev0 `+0.024707`, dev1 `-0.114204`, dev2 `+0.518693` s; max abs `0.5187 s`, far above 0.01 s. The engine's PASS criterion (`helps==3 and pooled<=-0.02`) does not include level.
- The saved artifact contains only per-fold **validation** predictions (dev0 689, dev1 688, dev2 688 rows), not the train-row predictions. The level-neutral gate needs train predictions to measure/remove the level; the current artifact is therefore insufficient for the promised next-stage gate unless the world is refit and `meta['train_predictions']` is saved.
- Verdict: `huber_c16` is a local PASS under a weaker threshold, not a valid S4 gate pass.

### 20.4 Other new results
- `research/newpool/eval_ledger.jsonl` (32 records at check time): 0 `gate=true`; no `level` field; latest bests have positive `sel_mean`, e.g. `new_k16_a0.3 sel +0.00559, conf +0.00628, test -0.00101`. No valid pass.
- The `resident_chain.py` eval loop only reproduces `eval_newpool.py`; it does not fix the missing level field.
- `dream_engine.py` process was restarted at 15:46:39; the 15:46:29 `huber_c21 start` line belongs to the previous PID and has no completed ledger record. The new engine continues generating worlds with the flawed gate described above.

### 20.5 Decision
- Freeze = NO. No valid pass. T2 = time 0.034711 / score 96.5116 stands.
- Continue the current WORLD engine as implemented = NO: its PASS threshold is only 20 ms, it records no level, its saved PASS artifact lacks train predictions needed for level-neutralisation, and its per-world results are not reproducible.
- Switch/patch = YES: either (a) patch the engine to save train predictions, apply per-partition level neutralisation and the S4 bar, or (b) move to the pre-committed untested |t|>=2 cell/new information mechanism.
- Nothing was submitted, frozen, or deleted. The running user processes were left running; they are not ours to stop without a decision.


---

## 21. 16:16 WORLD audit: wf10_c19 and huber_both_c20

- Baseline re-verified: `dream_engine.py` still uses `PARENT[f] = mean(six base seeds)`; independent comparison to `_common.parent_t` gives `max|diff| = 0.0`.
- `wf10_c19`: per_fold dev0 `+0.009208`, dev1 `+0.001354`, dev2 `+0.094453`; pooled `+0.035005 s`; helps `0/3`. Positive delta and no fold consistency -> BAN wf10 is correct. No level field exists; the engine does not compute one.
- `huber_both_c20`: per_fold dev0 `+0.129026`, dev1 `-0.022725`, dev2 `+0.049335`; pooled `+0.051878 s`; helps `1/3`. It is not a candidate: pooled is positive and consistency is 1/3. No level field.
- `huber_c16` remains the only saved PASS (`-0.037313 s`, 3/3). Its prior defects stand: below S4's -0.05 s bar, raw levels +0.0247/-0.1142/+0.5187 s, and the saved npz contains validation rows only (no train predictions for the level-neutral gate).
- Code/process consistency flag: `dream_engine.py` mtime is `16:16:39`, while the currently running PID 1896 started at `16:06:01`; the running process may not include the latest on-disk edits. The current source still has no `train_predictions`/`level` recording and no S4 check; its PASS condition remains `helps==3 and pooled<=-0.02`.
- Decision unchanged: freeze=NO; 0 valid passes; continue the current engine as implemented=NO; switch/patch=YES; T2 = time 0.034711 / score 96.5116 stands. No submission.


---

## 22. 16:46-16:47 WORLD audit: bs64_c50 and a weakened engine gate

### 22.1 bs64_c50
- Baseline verified again: `dream_engine.py` uses the exact six-seed parent (`max|diff| = 0.0` vs `_common.parent_t`).
- Ledger: per_fold dev0 `-0.028328`, dev1 `+0.056436`, dev2 `-0.042615`; pooled `-0.004836 s`; helps `2/3`.
- Mixed sign / 2-of-3 consistency and only ~4.8 ms pooled improvement. It is **not a PASS** under either the old threshold (`helps==3 and pooled<=-0.02`) or the new one (`-0.005`). No level field exists; no promotion.
- Current on-disk axes include many parameter mutations (`bs64`, `ep600`, `wd01`, `lr2`, `w20`, `w32`, `wf10`, `pat20`, `huber_w32`, etc.); the search itself is a genuinely different mechanism, but its gate is not the S4 gate.

### 22.2 New blocking flag: the engine was restarted with a weakened PASS threshold
- At `16:46:38` `Z:\driver\dream_engine.py` changed; at `16:46:40` a new `dream_engine.py` process (PID 18008) started and began cycling from `c1` again. It therefore loaded the new on-disk gate.
- Current source lines 112-114:
  - `if helps == 3 and pooled <= -0.005:`
  - `say('PASS %s: cross-fold consistent and >=20ms -> promote to pool for the level-neutral gate')`
  The message says `>=20ms`, but the numerical condition is only **5 ms**. This is 10x weaker than the message and 10x weaker than S4's `<= -0.05 s`.
- The current source still has **no level predicate**, no `meets_S4`/15-of-15 check, and saves only per-fold validation predictions (`train_predictions` is not written). The previous `huber_c16.npz` defects therefore apply to any new PASS as well.
- The engine now also has a `promising` set: worlds with `helps >= 2 and pooled < 0` are re-run with more seeds. That is a reasonable search heuristic, but it makes the absence of a real level/S4 gate more dangerous.

### 22.3 Decision
- `bs64_c50` itself: no action; BAN does not apply because 2/3 is not 0/3, but it is not a candidate.
- Overall: still 0 valid passes; freeze = NO; nothing submitted; T2 = 0.034711 / 96.5116 stands.
- **Recommendation: stop or patch the running engine before it writes any new PASS artifact.** The required patch is: (a) restore the S4 magnitude bar, (b) record and enforce the per-partition level predicate, and (c) save `meta['train_predictions']` so a level-neutral gate is possible. Otherwise switch to the pre-committed `|t|>=2`/new-information mechanism.
- I did not stop the running process; it is a user process.


---

## 23. 17:15 WORLD audit: w32_c59, ep600 BAN, and five false PASS artifacts

### 23.1 Current status item
- `BAN ep600 (2/2)`: correct; all observed ep600 worlds were positive/0-of-3.
- `w32_c59`: per_fold dev0 `-0.048076`, dev1 `+0.046985`, dev2 `+0.009279`; pooled `+0.002729 s`; helps `1/3`. Not a candidate; no level field.
- `resident_chain`/`eval_newpool.py` best remains `new_k16_a0.3`: `sel +0.00559`, `conf +0.00628`, `test -0.00101`, `level-n/a`, `gate=False`, `S4=False`. It uses the true six-seed parent, but the ledger has no level field and the eval neutralises on the evaluation rows themselves, so it is not a valid gate pass.

### 23.2 The real problem: the weakened engine is now saving false PASS artifacts
The engine was restarted at 16:46:40 with the on-disk gate `helps==3 and pooled<=-0.005` (5 ms). It has since saved five `dream_engine/*.npz` artifacts. Audited directly from the saved predictions against `_common.parent_t` (baseline max|diff| = 0.0):

| artifact | pooled delta | helps | raw level per fold (max abs) | S4 magnitude (-0.05)? | valid level? |
|---|---:|---:|---:|---|---|
| `huber_c16.npz` | -0.037313 s | 3/3 | +0.0247 / -0.1142 / +0.5187 (0.5187) | no | no |
| `deep_c35.npz` | -0.021765 s | 3/3 | -0.3967 / +0.0179 / +0.0621 (0.3967) | no | no |
| `deep_c39.npz` | -0.020167 s | 3/3 | +0.1256 / +0.1029 / -0.2277 (0.2277) | no | no |
| `narrow_c41.npz` | -0.038540 s | 3/3 | +0.0957 / -0.0100 / -0.1272 (0.1272) | no | no |
| `huber_c42.npz` | -0.016621 s | 3/3 | -0.0615 / +0.0403 / +0.1525 (0.1525) | no | no |

All five fail S4's magnitude bar (`pooled` is greater than `-0.05`) and all have raw level shifts far above the 0.01 s invariant. The npz files contain per-fold validation predictions only; there are no train predictions, so the promised level-neutral gate cannot be run from these artifacts as-is.

The current engine process PID 18008 is still running and can continue producing these false PASSes. Its gate is 10x weaker than S4 and lacks the level predicate.

### 23.3 Decision
- No valid pass. Freeze = NO. Nothing submitted. T2 = 0.034711 / 96.5116 stands.
- Continue the current engine as implemented = NO. The engine is now actively producing invalid PASS artifacts.
- Stop or patch PID 18008 before further worlds = **urgent recommendation**. Required patch: restore the S4 magnitude bar, record and enforce the per-partition level predicate, and save `meta['train_predictions']`.
- Otherwise switch to the pre-committed |t|>=2/new-information mechanism.
- I did not stop the user process; explicit instruction is required to kill or patch it.


---

## 24. 17:45 WORLD audit: huber_both_c76 and two more false PASS artifacts

### 24.1 Status item
- `huber_both_c76`: per_fold dev0 `+0.049457`, dev1 `-0.017402`, dev2 `+0.108920`; pooled `+0.046992 s`; helps `1/3`. Not a candidate; no level field.
- `bivariate_c77` had just started at the time of the status line.
- `resident_chain` CHAIN eval is unchanged: best `new_k16_a0.3`, `sel +0.00559`, `conf +0.00628`, `test -0.00101`, `level-n/a`, `gate=False`, `S4=False`.

### 24.2 Two more artifacts saved by the weakened engine
- `wf10_c66.npz` (17:29:49): per_fold `-0.013212 / -0.036544 / -0.034937`; pooled `-0.028231 s`; helps 3/3; raw level shifts `-0.147358 / -0.227724 / +0.337019` (max abs 0.337019 s).
- `huber_c70.npz` (17:37:28): per_fold `-0.003623 / -0.025890 / -0.004056`; pooled `-0.011190 s`; helps 3/3; raw level shifts `+0.214383 / +0.212406 / +0.274168` (max abs 0.274168 s).

Both fail S4's `<= -0.05 s` magnitude bar, both have raw level shifts far above 0.01 s, and both contain validation-row predictions only (no train predictions for the level-neutral gate).

The current set of invalid `dream_engine` PASS artifacts is now:
`huber_c16`, `deep_c35`, `deep_c39`, `narrow_c41`, `huber_c42`, `wf10_c66`, `huber_c70` — **7 artifacts, 0 valid S4 passes.**

### 24.3 Decision
- No valid pass. Freeze = NO. Nothing submitted. T2 = 0.034711 / 96.5116 stands.
- Continue current engine as implemented = NO.
- Stop or patch PID 18008 = urgent. Its gate remains `helps==3 and pooled<=-0.005` (5 ms) and it keeps writing false PASS files.
- I did not stop or patch the user process; explicit instruction is required.


---

## 25. 18:15 WORLD audit: deep_c97 and the growing false-PASS set

### 25.1 deep_c97
- Ledger: dev0 `-0.014036`, dev1 `-0.054654`, dev2 `-0.016801`; pooled `-0.028497 s`; helps `3/3`.
- Saved `deep_c97.npz` reproduces exactly: pooled `-0.028497 s`, raw levels `-0.254351 / -0.331879 / -0.357827` (max abs 0.357827 s).
- Baselines are still the true six-seed parent (`max|diff| = 0.0` vs `_common.parent_t`).
- It fails S4's `<= -0.05 s` magnitude bar and violates the 0.01 s level invariant; the npz has validation rows only, so the level-neutral gate cannot be run from it.

### 25.2 Full invalid-PASS inventory (all saved under the 5 ms engine gate)
| artifact | pooled delta | helps | max abs raw level | S4 (-0.05 s) |
|---|---:|---:|---:|---|
| `huber_c16.npz` | -0.037313 s | 3/3 | 0.518693 s | fail |
| `deep_c35.npz` | -0.021765 s | 3/3 | 0.396682 s | fail |
| `deep_c39.npz` | -0.020167 s | 3/3 | 0.227669 s | fail |
| `narrow_c41.npz` | -0.038540 s | 3/3 | 0.127229 s | fail |
| `huber_c42.npz` | -0.016621 s | 3/3 | 0.152545 s | fail |
| `wf10_c66.npz` | -0.028231 s | 3/3 | 0.337019 s | fail |
| `huber_c70.npz` | -0.011190 s | 3/3 | 0.274168 s | fail |
| `deep_c82.npz` | -0.019380 s | 3/3 | 0.626706 s | fail |
| `deep_c85.npz` | -0.020244 s | 3/3 | 0.159089 s | fail |
| `deep_c91.npz` | -0.016852 s | 3/3 | 0.261023 s | fail |
| `deep_c95.npz` | -0.020973 s | 3/3 | 0.342889 s | fail |
| `deep_c97.npz` | -0.028497 s | 3/3 | 0.357827 s | fail |

The engine has now produced **12 PASS artifacts, 0 of which meet S4**; all are level-confounded and artifact-incomplete.

### 25.3 Decision
- No valid pass. Freeze = NO. Nothing submitted. T2 = 0.034711 / 96.5116 stands.
- Continue current engine as implemented = NO.
- Stop or patch PID 18008 = urgent; the 5 ms gate continues to add invalid PASS files.
- I did not stop or patch the user process; explicit instruction is required.


---

## 26. 18:45 WORLD audit: aux_low_c118 and three more false PASS artifacts

### 26.1 Status item
- `aux_low_c118`: per_fold dev0 `+0.023249`, dev1 `+0.007135`, dev2 `+0.070069`; pooled `+0.033484 s`; helps `0/3`. Positive on every fold -> BAN aux_low (2/2) is correct; no level field.
- `w32_c119` had started but had no completed record at check time.

### 26.2 New false PASS artifacts since §25
- `deep_c102.npz` (18:26:06): pooled `-0.016349 s`, 3/3, max abs raw level `0.399463 s`.
- `huber_c107.npz` (18:32:33): pooled `-0.023462 s`, 3/3, max abs raw level `0.227166 s`.
- `huber_c111.npz` (18:38:26): pooled `-0.021290 s`, 3/3, max abs raw level `0.147568 s`.

All fail S4's `<= -0.05 s` bar and violate the 0.01 s level invariant; like the others, they save validation predictions only.

The invalid `dream_engine` PASS inventory is now **15 artifacts, 0 valid S4 passes**; PID 18008 continues to run with the 5 ms gate.

A separate `retrain_check.py` process started at 18:46:07 (expert reproducibility check, not audited here).

### 26.3 Decision
- No valid pass. Freeze = NO. Nothing submitted. T2 = 0.034711 / 96.5116 stands.
- Continue current engine as implemented = NO.
- Stop or patch PID 18008 = urgent.
- I did not stop or patch the user process; explicit instruction is required.


---

## 27. 19:15 WORLD audit: huber_c141 / deep_c142 / narrow_c125

### 27.1 Status items
- `huber_c141`: per_fold dev0 `+0.027843`, dev1 `-0.017832`, dev2 `+0.069243`; pooled `+0.026418 s`; helps `1/3`. Not a candidate; no level field.
- `deep_c142`: per_fold dev0 `-0.043238`, dev1 `+0.005809`, dev2 `-0.018139`; pooled `-0.018522 s`; helps `2/3`. It is PROMISING under the engine's heuristic but is not a PASS (2/3) and still has no level field.

### 27.2 Another false PASS artifact
- `narrow_c125.npz` (18:58:16): per_fold `-0.020640 / -0.002791 / -0.007915`; pooled `-0.010449 s`; helps 3/3; max abs raw level `0.110532 s`.
- It fails S4's `<= -0.05 s` bar and the 0.01 s level invariant, and contains validation rows only.

The invalid `dream_engine` PASS inventory is now **16 artifacts, 0 valid S4 passes**. PID 18008 is still running with the 5 ms gate.

### 27.3 Decision
- No valid pass. Freeze = NO. Nothing submitted. T2 = 0.034711 / 96.5116 stands.
- Continue current engine as implemented = NO.
- Stop or patch PID 18008 = urgent.
- I did not stop or patch the user process; explicit instruction is required.


---

## 28. 19:45 WORLD audit: huber_c163 / narrow_c164 / two more false PASSes

### 28.1 Status items
- `CHAIN: eval` is unchanged: `new_k16_a0.3`, `sel +0.00559`, `conf +0.00628`, `test -0.00101`, `level-n/a`, `gate=False`, `S4=False`.
- `huber_c163`: per_fold dev0 `+0.019032`, dev1 `-0.020957`, dev2 `+0.015749`; pooled `+0.004608 s`; helps `1/3`. Not a candidate; no level field.
- `narrow_c164` had just started; no completed record at check time.

### 28.2 Two more false PASSes
- `narrow_c154.npz` (19:32:34): per_fold `-0.000382 / -0.014221 / -0.033031`; pooled `-0.015878 s`; helps 3/3; max abs raw level `0.126239 s`.
- `deep_c158.npz` (19:37:03): per_fold `-0.014827 / -0.033462 / -0.020106`; pooled `-0.022799 s`; helps 3/3; max abs raw level `0.238943 s`.

Both fail S4's `<= -0.05 s` bar and the 0.01 s level invariant; both save validation predictions only. The invalid PASS inventory is now **18 artifacts, 0 valid S4 passes**.

PID 18008 continues running with the 5 ms gate.

### 28.3 Decision
- No valid pass. Freeze = NO. Nothing submitted. T2 = 0.034711 / 96.5116 stands.
- Continue current engine as implemented = NO.
- Stop or patch PID 18008 = urgent.
- I did not stop or patch the user process; explicit instruction is required.


---

## 29. 20:14 WORLD audit: w32_c183 and three more false PASSes

### 29.1 Status items
- `CHAIN: eval` unchanged: `new_k16_a0.3`, `sel +0.00559`, `conf +0.00628`, `test -0.00101`, `level-n/a`, `gate=False`, `S4=False`.
- `w32_c183`: per_fold dev0 `-0.037591`, dev1 `+0.067847`, dev2 `+0.051137`; pooled `+0.027210 s`; helps `1/3`. Not a candidate; no level field.
- `narrow_c184` had just started; no completed record at check time.

### 29.2 Three more false PASSes
- `huber_c166.npz` (19:50:39): pooled `-0.019186 s`, 3/3; max abs raw level `0.181234 s`.
- `narrow_c178.npz` (20:08:23): pooled `-0.021508 s`, 3/3; max abs raw level `0.210949 s`.
- `huber_c181.npz` (20:12:10): pooled `-0.015195 s`, 3/3; max abs raw level `0.278309 s`.

All fail S4's `<= -0.05 s` bar and the 0.01 s level invariant; all save validation predictions only.

The invalid `dream_engine` PASS inventory is now **21 artifacts, 0 valid S4 passes**. PID 18008 continues running with the 5 ms gate.

### 29.3 Decision
- No valid pass. Freeze = NO. Nothing submitted. T2 = 0.034711 / 96.5116 stands.
- Continue current engine as implemented = NO.
- Stop or patch PID 18008 = urgent.
- I did not stop or patch the user process; explicit instruction is required.


---

## 30. 20:45 WORLD audit: deep_c205 and one more false PASS

### 30.1 Status items
- `CHAIN: eval` unchanged: `new_k16_a0.3`, `sel +0.00559`, `conf +0.00628`, `test -0.00101`, `level-n/a`, `gate=False`, `S4=False`.
- `deep_c205`: per_fold dev0 `+0.023682`, dev1 `+0.083563`, dev2 `-0.026743`; pooled `+0.026834 s`; helps `1/3`. Not a candidate; no level field.
- `deep_c206` had just started; no completed record at check time.

### 30.2 One more false PASS
- `deep_c192.npz` (20:28:38): per_fold `-0.013146 / -0.026652 / -0.025795`; pooled `-0.021864 s`; helps 3/3; max abs raw level `0.647125 s`.

It fails S4's `<= -0.05 s` bar and the 0.01 s level invariant; validation predictions only.

The invalid `dream_engine` PASS inventory is now **22 artifacts, 0 valid S4 passes**. PID 18008 continues running with the 5 ms gate.

### 30.3 Decision
- No valid pass. Freeze = NO. Nothing submitted. T2 = 0.034711 / 96.5116 stands.
- Continue current engine as implemented = NO.
- Stop or patch PID 18008 = urgent.
- I did not stop or patch the user process; explicit instruction is required.


---

## 31. 21:15 WORLD audit: w32_c229 and three more false PASSes

### 31.1 Status items
- `CHAIN: eval` unchanged: `new_k16_a0.3`, `sel +0.00559`, `conf +0.00628`, `test -0.00101`, `level-n/a`, `gate=False`, `S4=False`.
- `w32_c229`: per_fold dev0 `-0.036594`, dev1 `+0.038018`, dev2 `+0.011446`; pooled `+0.005295 s`; helps `1/3`. Not a candidate; no level field.
- `w32_c230` had just started; no completed record at check time.

### 31.2 Three more false PASSes
- `deep_c213.npz` (20:57:43): pooled `-0.023231 s`, 3/3; max abs raw level `0.210364 s`.
- `huber_c214.npz` (20:59:35): pooled `-0.009804 s`, 3/3; max abs raw level `0.309637 s`.
- `deep_c227.npz` (21:13:23): pooled `-0.037696 s`, 3/3; max abs raw level `0.243124 s`.

All fail S4's `<= -0.05 s` bar and the 0.01 s level invariant; all are validation-predictions-only.

The invalid `dream_engine` PASS inventory is now **25 artifacts, 0 valid S4 passes**. PID 18008 continues running with the 5 ms gate.

### 31.3 Decision
- No valid pass. Freeze = NO. Nothing submitted. T2 = 0.034711 / 96.5116 stands.
- Continue current engine as implemented = NO.
- Stop or patch PID 18008 = urgent.
- I did not stop or patch the user process; explicit instruction is required.


---

## 32. 21:46 WORLD audit: deep_c252 and five more false PASSes

### 32.1 Status items
- `CHAIN: eval` unchanged: `new_k16_a0.3`, `sel +0.00559`, `conf +0.00628`, `test -0.00101`, `level-n/a`, `gate=False`, `S4=False`.
- `deep_c252`: pooled `+0.01033 s`; helps `2/3`. Positive pooled, not a candidate; no level field.
- `deep_c253` had just started.

### 32.2 Five more false PASSes
- `deep_c233.npz` (21:19:13): pooled `-0.026041 s`; max abs raw level `0.270451 s`.
- `deep_c234.npz` (21:19:43): pooled `-0.030995 s`; max abs raw level `0.194517 s`.
- `deep_c238.npz` (21:25:18): pooled `-0.039980 s`; max abs raw level `0.312098 s`.
- `deep_c247.npz` (21:38:16): pooled `-0.026011 s`; max abs raw level `0.338715 s`.
- `deep_c249.npz` (21:41:18): pooled `-0.010075 s`; max abs raw level `0.350067 s`.

All fail S4's `<= -0.05 s` bar and the 0.01 s level invariant; all save validation predictions only.

The invalid `dream_engine` PASS inventory is now **30 artifacts, 0 valid S4 passes**. PID 18008 continues running with the 5 ms gate and is approaching its 22:00 deadline.

### 32.3 Decision
- No valid pass. Freeze = NO. Nothing submitted. T2 = 0.034711 / 96.5116 stands.
- Continue current engine as implemented = NO.
- Stop or patch PID 18008 = urgent; if it is allowed to finish, all 30 saved PASS artifacts must be treated as invalid.
- I did not stop or patch the user process; explicit instruction is required.


---

## 33. FINAL audit: 22:00 deadline reached, Dream engine exited

### 33.1 Final engine result
- Engine process PID 18008 exited at the 22:00 deadline.
- `research/dream_engine/worlds.jsonl`: **443** world records.
- `research/dream_engine/*.npz`: **35** promoted artifacts.
- `FINAL_20260930.md`: standard gate passes **0**; fourth-level confirmation **0 / 35**; best promoted world `deep_c238` pooled `-0.03998 s`, helps 3/3.

### 33.2 Independent final audit of the 35 promoted artifacts
- Baseline verified again against `_common.parent_t`: `max|diff| = 0.0` (true six-seed parent).
- Recomputed pooled delta and raw level shift for all 35 npz files:
  - **S4 passes (`pooled <= -0.05 s`): 0.**
  - minimum pooled delta: `-0.039980 s` (`deep_c238`), still 0.01002 s short of the bar.
  - maximum absolute raw level shift: `0.647125 s`.
  - all 35 contain per-fold validation predictions only; no train predictions for a level-neutral gate.
- Thus the engine's `promoted=35, gate_pass=0, fourth_level=0/35` headline is correct, and independently none of the 35 is a valid S4 candidate.

### 33.3 Status and decision
- `CHAIN: eval` unchanged: `new_k16_a0.3`, `sel +0.00559`, `conf +0.00628`, `test -0.00101`, `level-n/a`, `gate=False`, `S4=False`.
- No valid pass. Freeze = NO. Nothing submitted. T2 = 0.034711 / 96.5116 stands.
- The Dream-engine mechanism is exhausted for tonight: 0 valid S4 passes after 443 worlds. Per S6, switch to a different mechanism rather than re-tuning this one.
- Next candidate directions: (1) new base structure / new information under the six-seed ProductAugmented pipeline; (2) the pre-committed untested cross-fold-consistent `|t|>=2` cell; (3) process/gate repair: require recorded per-partition level and S4 magnitude before any promotion.
- The user's remaining decision is unchanged: log-and-hold per S4, or explicitly authorise one official receipt after a corrected kit. No auto-submission.


---

## 34. 2026-10-01 00:35-00:45 audit: T2W07b official best, fine/stage2 sweeps, new tickets

### 34.1 Official receipt update
`RECEIPTS.md` records a new official receipt (2026-10-01, 4 tickets):
- `2494b5ae  T2W07b(train-time corrected)` iron `0.035057`, time `0.034684` -> **96.5130 (+0.0014 vs T2) = NEW OFFICIAL BEST**.
- `92e58bfb  iron k=3.5 + W07b time` -> 96.5127.
- `7bf9159a  iron k=3.5 + T2 time` -> 96.5114 (iron extrapolation negative).
- `dc1e2532 narrow_c41` -> 96.5067; `1bc08ff8 deep_c238` -> 96.4990.

**The pre-registered "T2 stands as official champion" invariant is now superseded by the official receipt: T2W07b is the official best.** `READY.md` still says T2 96.5116; that status line is stale.

### 34.2 PC+ATTENTION
- Baseline is the true six-seed parent; the line reports per-fold deltas and helps.
- All observed runs: **0/3 helps**, with pooled deltas from +0.746 to +1.45 s in the later batch, and earlier divergent runs up to +16221 s (physically impossible; training/normalization bug).
- No level field; no candidate. This mechanism is falsified for this implementation.

### 34.3 Fine sweep / stage2 sweep
- Baseline: `P = w*MDV + (1-w)*M6`, where `MDV = 2*champion_reference - mean(2 champion experts)` and `M6 = mean(six base seeds)`. This is a true local parent construction, not HGB.
- Level is recorded as the max per-partition residual shift after train-measured level subtraction, matching the `t2dd3`-style predicate.
- Best fine sweep: `w0.74_a0.45_k12_robust`: level `0.0500`, sel `-0.033182`, conf `-0.035566`, test `-0.034708`, neg `9/9/9`. Fails the S4 magnitude bar and the 0.01 s level invariant.
- Best stage2: `w0.78_a0.55_k16_mae`: level `0.0631`, sel `-0.043119`, conf `-0.041923`, test `-0.044127`, neg `10/9/9`. Also fails S4 magnitude and level.
- Independent re-run of these configs reproduces the JSON values exactly.
- The label `safe(level<=0.045)=34` uses a **relaxed 0.045 threshold and 10/10/9 fold counts**, not the pre-registered `|level|<0.01` + S4 `<=-0.05 s` rule. None of the 128 fine-sweep or 160 stage2 configs has `level < 0.01`; the minimum fine sweep level is `0.0257` and the minimum stage2 level is `0.0384`. **0 valid passes in these sweeps.**

### 34.4 New frozen tickets `w74a45k16_robust` / `w74a45k20_mae`
- Tickets and zips exist (00:45:32); no official receipt for either.
- Both are globally centred to the T2 time mean and iron columns are byte-identical to T2. But:
  - Local fine-sweep levels are `0.0492` (`k16_robust`) and `0.0467` (`k20_mae`), both >0.01.
  - S4 deltas are only around `-0.035..-0.037 s`, not `<= -0.05 s`.
  - `make_best_ticket.py` uses `base6 = [m for m in mem if m["tag"] == "base"]`, i.e. **7 base-tag entries including 260975**, not the canonical six seeds. The resulting time column differs from the six-seed recipe by mean `0.00943 s`, max `0.09418 s` on the 322 rows.
- Therefore these are **frozen ahead of the gate** and are not valid S4 passes. Do not submit them without explicit user authorization; if a receipt test is intended, rebuild with the canonical six-seed formula and the correct local gate first.

### 34.5 Decision
- Official champion: **T2W07b, score 96.5130** (T2 96.5116 is superseded).
- New tickets: **freeze = NO; no submission.**
- Mechanism: the level-controlled shape-change family is the only mechanism with official positive transfer (T2W07b), so it is worth continuing, but the current sweeps optimize `shape - 60*level` and explore level 0.026-0.063; none satisfies the pre-registered `level<0.01` + S4 `<=-0.05 s` gate. Re-run under hard level/S4 constraints.
- PC+ATTENTION: switch away; 0/3, huge positive deltas.
- No auto-submission.


---

## 35. 2026-10-01 11:46 RALLY audit and decision

### 35.1 Scope
The #27-#46 wake-ups were stale re-deliveries of the 00:48 audit. The new evidence is the RALLY loop:
`driver/rally_loop.py` PID 8676 (started 11:36:34), running until 2026-10-02 10:00.

### 35.2 Baseline and level
- Baseline: `P = w*MDV + (1-w)*M6`, where `MDV = 2*champion_reference - mean(2 champion experts)` and `M6 = mean(six base seeds)`. This is the same true local parent construction as the fine sweeps, not HGB.
- Level: recorded as max per-partition residual `|mean(pred-par parent)|` after train-measured level subtraction.
- I independently re-ran every RALLY config; the ledger values reproduce exactly.

| round | config | level | sel | conf | test | neg | obj = sel-60*level |
|---:|---|---:|---:|---:|---:|---|---:|
| 1 | w0.74 a0.45 k16 robust | 0.0492 | -0.03517 | -0.03594 | -0.03464 | 10/9/9 | -2.9898 |
| 2 | w0.76 a0.49 k16 mae | 0.0550 | -0.03934 | -0.03847 | -0.04059 | 10/9/9 | -3.3372 |
| 3 | w0.78 a0.55 k18 mae | 0.0592 | -0.04300 | -0.04223 | -0.04333 | 10/9/9 | -3.5933 |
| 4 | w0.78 a0.60 k20 robust | 0.0670 | -0.04294 | -0.04312 | -0.04235 | 9/9/9 | -4.0649 |
| 5/6 | w0.78 a0.60 k22 robust | 0.0687 | -0.04220 | -0.04304 | -0.04151 | 9/9/9 | -4.1616 |

All rounds fail the pre-registered S4 magnitude (`sel/test <= -0.05`) and the original level `<0.01` predicate. By the receipt-informed objective, rounds 3-6 are **worse than round 1**: shape improves slightly but dispersion rises faster (objective -3.59, -4.06, -4.16 vs -2.99). The rally loop is not improving the frontier.

### 35.3 Official receipt context
- Official best is now **T2W07b = 96.5130** (time 0.034684), superseding T2 96.5116. `READY.md` was updated at 01:05 to reflect this.
- The official W07b result had per-partition dispersion ~0.052 and still transferred positively (+0.0014), so the old strict `dispersion<0.01` invariant was too strict; the official metric penalises the **global** mean shift, which all frozen tickets neutralise to zero by construction.
- Best unsubmitted candidate remains `w0.74_a0.45_k16_robust`: shape -0.03517/-0.03594/-0.03464, dispersion 0.0492, global mean shift zero, iron unchanged; strictly better than W07b on both local axes (shape -0.0352 vs -0.0302; dispersion 0.0492 vs 0.0522). Expected official +0.0015..+0.0025 if the ~21% transfer ratio holds.
- This candidate has **no official receipt**. It is exactly the user-authorisation decision, not an automatic submission.

### 35.4 Action risk in the rally loop
`rally_loop.py` auto-builds a ticket/zip whenever `sel < 0 and neg.count("10") >= 2 and level < 0.055`. That is **not** the pre-registered S4/level gate and can freeze new artifacts unattended. Current rounds 3-6 have level >0.055, so they have not triggered it, but later random rounds can. Recommend stopping or patching PID 8676; do not let it generate further unattended tickets.

### 35.5 Decision
- Formal pre-registered gate: **0 valid passes; freeze new rally auto-tickets = NO; no auto-submission.**
- Continue current rally loop = **NO** (rounds 3-6 are dominated by round 1 on the receipt-informed objective).
- Switch/stop: stop or patch `rally_loop.py`; if continuing, require a hard gate rather than `level<0.055`.
- Best candidate for a single user-authorised official receipt: `w0.74_a0.45_k16_robust` (`D:\AI+钢铁1\求放过_w74a45k16_robust_bf_tap_predict_round2.zip`), pending explicit user approval.
- Official champion: **T2W07b, 96.5130.**
- No processes were stopped by this audit.


---

## 36. 2026-10-01 12:12-12:16 RALLY restart audit

### 36.1 What changed
`rally_loop.py` was restarted at 12:03:58 (PID 25416, source mtime 12:03:58). Its new initial frontier is lower-w / lower-alpha, so it is exploring a **lower-dispersion, smaller-shape** region and auto-building tickets much more often.

Baseline/level definition is unchanged and independently verified:
`P = w*MDV + (1-w)*M6`; level = max per-partition residual shift after train-level subtraction. Re-running each config reproduces the ledger exactly.

| new round | config | level | sel | conf | test | neg | obj = sel-60*level | ticket |
|---:|---|---:|---:|---:|---:|---|---:|---|
| 1 | w0.70 a0.35 k20 robust | 0.0351 | -0.02869 | -0.02887 | -0.02835 | 10/9/9 | +2.079 | no |
| 2 | w0.69 a0.34 k24 robust | 0.0322 | -0.02723 | -0.02724 | -0.02724 | 10/9/9 | +1.906 | no |
| 3 | w0.69 a0.31 k28 robust | 0.0299 | -0.02624 | -0.02632 | -0.02648 | 10/10/9 | +1.765 | `rally_w69_a31_k28_robust` (12:08) |
| 4 | w0.68 a0.28 k26 mae | 0.0260 | -0.02408 | -0.02392 | -0.02391 | 10/10/9 | +1.539 | `rally_w68_a28_k26_mae` (12:10) |
| 5/6 | w0.67 a0.28 k26 mae | 0.0257 | -0.02322 | -0.02307 | -0.02305 | 10/10/9 | +1.519 | `rally_w67_a28_k26_mae` (12:12) |
| 7 | w0.66 a0.28 k24 robust | 0.0255 | -0.02178 | -0.02174 | -0.02173 | 10/9/9 | +1.507 | no |

All rounds still fail the pre-registered S4 magnitude (`<= -0.05 s`) and the original level `<0.01` predicate. The loop's objective has improved only because level fell, not because shape improved; shape magnitude is now **smaller** than the morning's w0.74 candidate.

### 36.2 Auto-frozen tickets and comparison
Three new zips were auto-built at 12:08-12:12:
- `求放过_rally_w69_a31_k28_robust_bf_tap_predict_round2.zip` (zip `92ce48ee...`)
- `求放过_rally_w68_a28_k26_mae_bf_tap_predict_round2.zip` (zip `a466a2d3...`)
- `求放过_rally_w67_a28_k26_mae_bf_tap_predict_round2.zip` (zip `950ade2e5c5f1230`, inner `74f41bb388509a52`)

Audit of `rally_w67_a28_k26_mae.csv`: 322 rows, global time mean shift `-1.85e-12 s` (neutralised), mean|Δ vs T2| `0.067412 s`, iron column byte-identical to T2. The other rally tickets follow the same builder.

Receipt-informed comparison:
- Official W07b: local shape `-0.0302`, dispersion `0.0522`, official `+0.0014` score.
- Morning `w74a45k16_robust`: shape `-0.0352`, dispersion `0.0492`, expected `+0.0015..+0.0025`; still the best expected candidate.
- New `rally_w67_a28_k26_mae`: shape `-0.0232`, dispersion `0.0257`; lower risk, but shape is ~77% of W07b and expected official gain is only ~`+0.0011` if the transfer ratio is linear. It is a safer but weaker candidate, not an improvement over W07b/w74.

### 36.3 Risk
`rally_loop.py` auto-builds a ticket whenever `sel < 0 and neg.count("10") >= 2 and level < 0.055`; it has now produced three zips in four minutes. This is not the pre-registered gate and can fill the tree with unattended artifacts. PID 25416 is still running until 2026-10-02 10:00.

### 36.4 Decision
- Formal pre-registered gate: **0 valid passes; freeze the newly auto-built rally tickets = NO; no auto-submission.**
- Continue this rally parameterisation = **NO**: it is now optimising lower dispersion at the cost of smaller shape and is dominated by `w74a45k16_robust` for expected official gain.
- Switch/stop: **stop or patch `rally_loop.py` (PID 25416)**; if continued, require a hard gate and explicit user authorisation before building further tickets.
- User decision remains: one official receipt for `w74a45k16_robust` (highest expected gain), or a lower-risk receipt for a rally low-dispersion ticket; both are optional and require explicit authorisation.
- Official champion: **T2W07b = 96.5130.**
- No processes were stopped by this audit.


---

## 37. 2026-10-01 12:42-12:46 RALLY plateau

### 37.1 Plateau evidence
The restarted RALLY loop (PID 25416) has been stuck on the same best since round 9:

`w0.66 a0.28 k20 mae`: level `0.025380`, sel `-0.021348`, conf `-0.020876`, test `-0.021716`, neg `10/10/9`, obj `+1.50147`.

Rounds 9 through 22 (12:20-12:46) report **the same candidate and same objective**. This is a plateau with zero new information, analogous to the earlier a4/a5 plateau.

### 37.2 Another auto-built ticket
At 12:20:02 the loop built `求放过_rally_w66_a28_k20_mae_bf_tap_predict_round2.zip` (zip `1b0fd643daac4d02...`, inner `b76f5f0e9d755531...`), plus earlier `rally_w69_a31_k28_robust`, `rally_w68_a28_k26_mae`, `rally_w67_a28_k26_mae`.

For `rally_w66_a28_k20_mae`:
- global time mean shift is neutralised to ~0 (same builder; iron byte-identical to T2);
- local shape `-0.02135`, dispersion `0.02538`;
- still fails the pre-registered S4 magnitude (`<= -0.05 s`) and level `<0.01`.

Receipt-informed estimate: if W07b's `+0.0014` for shape `-0.0302` is linear, this candidate is only about `+0.0010` expected; it is a safer but weaker candidate than W07b/w74.

### 37.3 Decision
- Formal gate: **0 valid passes; freeze the new auto-built rally tickets = NO; no auto-submission.**
- Continue current rally parameterisation = **NO** — it is now a verified plateau and is dominated by `w74a45k16_robust` for expected official gain.
- **Stop or patch `rally_loop.py` (PID 25416)**; the loop is running until 2026-10-02 10:00 and can keep auto-freezing dominated artifacts.
- User decision remains **one optional official receipt**: `w74a45k16_robust` for highest expected gain, or a low-dispersion rally ticket for lower risk. Explicit authorisation required.
- Official champion: **T2W07b = 96.5130.**
- No processes were stopped by this audit.


---

## 38. 2026-10-01 14:50 MIX-SHAPE audit

### 38.1 Baseline and level
`driver/mix_shape.py` builds:
- `P = mean(six base seeds)` on the 2065-row dev-fold union;
- baseline pool-aug `= 0.55*P + 0.45*mean(top-16 pool members by global MAE)`;
- candidate `= baseline + beta * centered shape of a family`;
- scoring over 30 partitions with train-level neutralisation; `disp` = max per-partition residual shift; objective `sel + 60*disp`.

The reported values reproduce exactly:

| arm | sel | test | disp | neg | obj |
|---|---:|---:|---:|---|---:|
| baseline pool-aug | -0.02425 | -0.02425 | 0.0486 | 10/10/10 | +2.89009 |
| +pinball beta=0.1 | -0.02383 | -0.02377 | 0.0383 | 10/10/10 | +2.27161 |

The `+pinball beta=0.1` improvement is almost entirely lower dispersion (`0.0486 -> 0.0383`); shape changes only by `0.00042 s`.

### 38.2 Gate status
- Formal S4: shape `-0.02383` > `-0.05` -> fail.
- Original level predicate: `disp 0.0383` > `0.01` -> fail.
- Under the receipt-informed transfer evidence, expected official gain is only ~`+0.0011`, below W07b (`+0.0014`) and below `w74a45k16_robust` (`+0.0015..+0.0025`).

### 38.3 Deployment tickets are void
`make_mix_tickets.py` built tickets for **huber** beta=0.1/0.2, not the pinball winner:
- `求放过_mix_hub10_bf_tap_predict_round2.zip` and `mix_hub20` have mean|Δ vs T2| of `2.12 s` / `4.22 s`, while the validated recipe predicts ~`0.07 s`.
- `READY.md` (15:0x update) flags both as **DO-NOT-SUBMIT**: deployment assembly does not match the validated fold recipe (ranking/cache mismatch suspected).
- No pinball deployment ticket exists, so the MIX-SHAPE best has no valid submission artifact.
- No official receipts exist for any mix ticket.

### 38.4 Comparison with trusted list
| candidate | shape | disp | calibrated expectation |
|---|---:|---:|---:|
| W07b (official) | -0.0302 | 0.0522 | +0.0014 |
| `w74a45k16_robust` (aggressive) | -0.0352 | 0.0492 | +0.0015..+0.0025 |
| `balanced_w70a40k24` | -0.0302 | 0.0384 | +0.0014 |
| `rally_w67_a28_k26_mae` (safest) | -0.0232 | 0.0257 | +0.0011 |
| MIX-SHAPE pinball beta=0.1 | -0.0238 | 0.0383 | ~+0.0011 |

MIX-SHAPE does not improve the frontier: it is a slightly safer but weaker version of the already-known `rally_w67`/balanced trade-off.

### 38.5 Decision
- Formal gate: **0 valid passes; freeze all MIX-SHAPE tickets = NO; no auto-submission.**
- Continue MIX-SHAPE = **NO** — dominated by existing trusted candidates, and its deployment build is inconsistent anyway.
- Do **not** submit `mix_hub10`/`mix_hub20`; they are explicitly void in `READY.md`.
- Best expected receipt candidate remains `w74a45k16_robust`; safest remains `rally_w67_a28_k26_mae` (or balanced `balanced_w70a40k24`). User authorisation required.
- Official champion: **T2W07b = 96.5130.**
- No processes were stopped by this audit.


---

## 39. 2026-10-01 15:41 MULTI audit

### 39.1 Baseline and level
`driver/multi_loop.py` (PID 9380, running until 2026-10-02 10:00) uses:
- `P = mean(six base seeds)` on the 2065-row dev-fold union;
- `base = w*MDV + (1-w)*P`;
- `out = P + extra*((1-a)*base + a*agg - P)`, where `agg` is mean/median/trimmed-mean of the top-k pool members by robust worst-subfold MAE;
- scoring over 30 partitions; `disp` = max per-partition residual shift after train-level subtraction; objective `sel + 60*disp`.
This is the true six-seed local parent construction, not HGB.

### 39.2 The reported candidate
The status line's `mean/base w0.66 a0.36 k20 x1.0` matches ledger/console values (in the current process it appears as r8; the `r10` label in the status line is stale/mislabeled):
- `disp = 0.08443`
- `sel = -0.047322`, `conf = -0.047471`, `test = -0.047291`
- `neg = 10/9/9`
- `obj = +5.01867`

It fails the pre-registered gate:
- S4 magnitude: `-0.04732 > -0.05` (short by 0.00268 s);
- level: `0.0844 > 0.01`, and even above the empirically dangerous ~0.08 region where `narrow_c41` (disp 0.081) officially regressed.

Receipt-informed risk: dispersion 0.0844 is worse than the W07b winner's 0.0522 and worse than the known narrow regression (0.081). It is not a safe receipt candidate.

### 39.3 Loop risk
`multi_loop.py` auto-builds a ticket whenever `sel < -0.02`, `neg.count("10") >= 2`, and `disp <= 0.05`. Current best has `disp 0.0844`, so no ticket yet; later random rounds could satisfy the condition and auto-freeze artifacts. There are currently no multi tickets in the root.

### 39.4 Decision
- Formal gate: **0 valid passes; freeze any MULTI auto-ticket = NO; no auto-submission.**
- The reported `w0.66 a0.36 k20 x1.0` candidate is **not** a valid S4 pass and is high-dispersion risk.
- Continue current MULTI parameterisation = **NO**; it is searching a region above the empirically safe dispersion and remains short of the S4 bar.
- Recommend **stop or patch PID 9380** so it does not auto-freeze more high-dispersion artifacts.
- Trusted one-receipt options remain: `w74a45k16_robust` (highest expected), `balanced_w70a40k24`, or `rally_w67_a28_k26_mae` (safest). Explicit user authorisation required.
- Official champion: **T2W07b = 96.5130.**
- No processes were stopped by this audit.


---

## 40. 2026-10-01 16:00-16:15 MULTI plateau / restart audit

### 40.1 Reported candidate
The status line reports `median w0.65 a0.49 k29 x1.0` repeatedly (r20/r30/r40). I re-ran `multi_loop.evaluate` and reproduce exactly:
- `disp = 0.074999`
- `sel = -0.059941`, `conf = -0.060032`, `test = -0.059796`
- `neg = 10/9/10`
- `obj = +4.44001`

Baseline remains `P = mean(six base seeds)`; scoring uses 30 partitions with train-level neutralisation; `disp` is the max per-partition residual shift. This is the true six-seed parent construction, not HGB.

### 40.2 Gate status
- S4 magnitude now passes (`-0.05994 <= -0.05`), but:
  - level fails (`0.075 > 0.01`),
  - partition consistency is `10/9/10`, not the required `15/15`,
  - dispersion 0.075 is above the empirically safe W07b region (0.0522) and close to `narrow_c41` (0.081), which officially regressed.
- Therefore this is **not** a valid formal pass and is a high-risk receipt candidate.

### 40.3 Loop state
- The MULTI loop process restarted: current PID **42732** (started 15:46:40), still running until 2026-10-02 10:00.
- It auto-builds tickets only when `sel < -0.02`, `neg.count("10") >= 2`, and `disp <= 0.05`; current best has `disp 0.075`, so **no multi tickets exist**.
- The reported best is plateaued/stale; the current process is cycling through high-dispersion random configs, with no improvement.

### 40.4 Decision
- Formal gate: **0 valid passes; freeze any MULTI auto-ticket = NO; no auto-submission.**
- Continue current MULTI parameterisation = **NO**; it is a high-dispersion plateau and dominated by the trusted candidates.
- **Stop or patch the MULTI loop (PID 42732)** so it does not auto-freeze artifacts or keep consuming cycles.
- Trusted one-receipt options remain: `w74a45k16_robust` (highest expected), `balanced_w70a40k24`, or `rally_w67_a28_k26_mae` (safest). Explicit user authorisation required.
- Official champion: **T2W07b = 96.5130.**
- No processes were stopped by this audit.


---

## 41. 2026-10-01 17:01-17:16 LOOP2 audit

### 41.1 Baseline and level
`driver/loop2.py` calls `verified_eval.evaluate` (self-checked against the known balanced config w0.70/a0.40/k20, expected sel ~ -0.0302) and uses:
- `Pw = w*MDV + (1-w)*M6` (six-seed parent + MDV);
- top-k pool members selected by worst-of-3-subfold MAE;
- `pred = (1-a)*Pw + a*agg`, then train-level neutralisation;
- `disp` = max per-partition residual shift; objective `sel + 60*disp`.

I re-ran `verified_eval.evaluate`; values match the logs exactly. This is a true local parent construction, not HGB.

### 41.2 Reported frontier
- r20/r30 plateau: `mean w0.69 a0.30 k24` -> `disp 0.02843`, `sel -0.025387`, `test -0.025353`, `neg 10/10/9`.
- r40: `mean w0.67 a0.28 k16` -> `disp 0.02820`, `sel -0.021680`, `test -0.021327`, `neg 10/9/9` (weaker shape, no ticket).

Both fail the formal S4 magnitude (`> -0.05`) and original level `<0.01`; consistency is not 15/15.

### 41.3 New QA-passed tickets
`loop2.py` auto-built two tickets (verified by `qa_loop2.py`: 322 rows, ids match, iron byte-identical, only result.csv, global mean neutralised):
- `求放过_loop2_mean_w74_a37_k16_bf_tap_predict_round2.zip`: shape `-0.03288`, disp `0.04049`, neg `10/10/9`, mean|Δ vs T2| `0.0720`, inner `05ee50bf...`.
- `求放过_loop2_mean_w69_a30_k24_bf_tap_predict_round2.zip`: shape `-0.02539`, disp `0.02843`, neg `10/10/9`, mean|Δ vs T2| `0.0667`, inner `c4d907d9...`.

These are not in the 15:16 READY trusted list yet; the r74 one is a credible new balanced/aggressive candidate, but it still fails the strict formal gate.

### 41.4 Comparison
| candidate | shape | disp | calibrated expectation |
|---|---:|---:|---:|
| `w74a45k16_robust` | -0.0352 | 0.0492 | +0.0015..+0.0025 |
| `loop2_mean_w74_a37_k16` | -0.0329 | 0.0405 | ~+0.0015 |
| `balanced_w70a40k24` | -0.0302 | 0.0384 | +0.0014 |
| `loop2_mean_w69_a30_k24` | -0.0254 | 0.0284 | ~+0.0012 |
| `rally_w67_a28_k26_mae` | -0.0232 | 0.0257 | +0.0011 |

LOOP2 produces useful lower-dispersion alternatives, but `w74a45k16_robust` remains the highest expected official gain. The loop's objective over-penalises dispersion relative to the receipt-calibrated expected gain, so it is now optimising a safer but weaker frontier.

### 41.5 Decision
- Formal gate: **0 valid passes; freeze/reject formal submission of all LOOP2 tickets = NO; no auto-submission.**
- LOOP2 tickets are QA-passed and can be added to the **user-consideration** list (r74 as balanced/aggressive; r69 as safer), but they are not formal S4 passes.
- Continue LOOP2 = **NO / stop recommended**: it is plateauing and optimising the wrong trade-off for expected official gain; stop or patch PID 40516.
- The one optional official receipt remains the user's decision. Highest expected: `w74a45k16_robust`; new balanced alternative: `loop2_mean_w74_a37_k16`; safest: `rally_w67_a28_k26_mae`.
- Official champion: **T2W07b = 96.5130.**
- No processes were stopped by this audit.


---

## 42. 2026-10-01 17:31-17:46 LOOP2 plateau / ultra-safe ticket

### 42.1 Reported config
Status line reports `mean w0.63 a0.29 k29`. Re-running `verified_eval.evaluate` matches:
- `disp = 0.025511`
- `sel = -0.020303`, `conf = -0.020220`, `test = -0.020266`
- `neg = 10/10/9`
- `obj = +1.51034`

It fails formal S4 (`> -0.05`) and the original `level < 0.01` predicate; consistency is 10/10/9, not 15/15.

### 42.2 Actual built ticket
The loop also built `求放过_loop2_mean_w63_a28_k29_bf_tap_predict_round2.zip` at 17:23:45 (note **a=0.28**, not 0.29). QA passes: 322 rows, ids/iron match, only `result.csv`, global mean neutralised; mean|Δ vs T2| = `0.0894`.
- `verified_eval` for this config: `disp = 0.024631`, `sel = -0.019901`, `test = -0.019865`, `neg = 10/10/9`, obj `+1.45796`.
- It is even weaker in shape than the status config; expected official gain is only ~`+0.0009` if linear.

### 42.3 Comparison
| candidate | shape | disp | calibrated expectation |
|---|---:|---:|---:|
| `w74a45k16_robust` | -0.0352 | 0.0492 | +0.0015..+0.0025 |
| `loop2_mean_w74_a37_k16` | -0.0329 | 0.0405 | ~+0.0015 |
| `loop2_mean_w69_a30_k24` | -0.0254 | 0.0284 | ~+0.0012 |
| `rally_w67_a28_k26_mae` | -0.0232 | 0.0257 | +0.0011 |
| `loop2_mean_w63_a28_k29` | -0.0199 | 0.0246 | ~+0.0009 |

The newest ticket is the safest but weakest; it does not improve the frontier. Rounds r60-r80 are plateauing or weakening (status/value mismatch indicates the loop's best is no longer advancing).

### 42.4 Decision
- Formal gate: **0 valid passes; freeze/reject formal submission of all LOOP2 tickets = NO; no auto-submission.**
- Continue LOOP2 = **NO**; it is plateauing and optimising an ultra-low-dispersion, low-shape region with lower expected official gain than the existing trusted candidates.
- **Stop or patch PID 40516 = recommended.**
- User one-receipt decision remains:
  - highest expected: `w74a45k16_robust`;
  - new balanced: `loop2_mean_w74_a37_k16`;
  - safest: `rally_w67_a28_k26_mae` (or ultra-safe `loop2_mean_w63_a28_k29`, expected ~+0.0009, below W07b).
- Official champion: **T2W07b = 96.5130.**
- No processes were stopped by this audit.


---

## 43. 2026-10-01 18:01-18:16 LOOP2 continuing plateau

- r100/r110: `mean w0.63 a0.29 k29` -> `disp 0.025511`, `sel -0.020303`, `test -0.020266`, `neg 10/10/9`; unchanged from previous audits.
- r120: `mean w0.67 a0.26 k20` -> verified `disp 0.025130`, `sel -0.021449`, `conf -0.021578`, `test -0.021212`, `neg 10/9/9`, obj `+1.48633`.
- Both fail formal S4 (`> -0.05`) and the original level `<0.01`; consistency is not 15/15.
- No new tickets since `loop2_mean_w63_a28_k29` at 17:23. r120 is slightly worse by objective than the existing best (`w0.63 a0.28 k29`, obj +1.45796) and does not trigger a ticket.
- Expected official gain of r120 is only ~`+0.0010` if linear, below `rally_w67_a28_k26_mae` (+0.0011) and W07b (+0.0014).
- Decision unchanged: formal freeze = NO; continue LOOP2 = NO; stop/patch PID 40516 recommended; official champion `T2W07b = 96.5130`; no auto-submission.


---

## 44. 2026-10-01 18:57-19:16 LOOP2 restart audit

### 44.1 Restart behavior
`loop2.py` restarted as PID **33524** at **18:50:51**. Because its `best=None` state reset, it re-entered the ticket-build branch and auto-built dominated tickets without comparing against the previous process's frontier. This is a process/integrity problem.

### 44.2 Reported result
`mean w0.68 a0.38 k29` verified by `verified_eval`:
- `disp = 0.035790`
- `sel = -0.028299`, `conf = -0.028190`, `test = -0.028255`
- `neg = 10/10/9`
- `obj = +2.11909`

It fails formal S4 (`> -0.05`) and the original level `<0.01`; consistency is not 15/15. Expected official gain is only ~`+0.0013` if linear, below W07b (+0.0014) and `w74a45k16_robust` (+0.0015..+0.0025).

### 44.3 New tickets are dominated
QA passes rows/ids/iron, but they do not improve the frontier:
- `求放过_loop2_mean_w74_a38_k16_…zip`: shape `-0.03328`, disp `0.04158`, mean|Δ vs T2| `0.0765`. Existing `loop2_mean_w74_a37_k16` is better: shape `-0.03288`, disp `0.04049`, mean|Δ| `0.0720`.
- `求放过_loop2_mean_w68_a38_k29_…zip`: shape `-0.02830`, disp `0.03579`, mean|Δ vs T2| `0.1194` (high relative to its local shape; deployment consistency suspicion). Dominated by `balanced_w70a40k24` (shape `-0.0302`, disp `0.0384`) and `loop2_mean_w69_a30_k24` (shape `-0.0254`, disp `0.0284`).

The previously built `loop2_mean_w74_a37_k16` was also overwritten at 18:48:54; its content hash/QA remains consistent, but the restart re-created artifacts.

### 44.4 Decision
- Formal gate: **0 valid passes; freeze/reject formal submission of the new LOOP2 tickets = NO; no auto-submission.**
- Continue LOOP2 = **NO**; it is restarting, re-freezing dominated candidates, and missing a persistent global frontier.
- **Stop or patch PID 33524 = recommended**; persist the best frontier across restarts and enforce S4/level review before ticket creation.
- User one-receipt decision remains:
  - highest expected: `w74a45k16_robust`;
  - balanced: `loop2_mean_w74_a37_k16`;
  - safest: `rally_w67_a28_k26_mae`.
- Official champion: **T2W07b = 96.5130.**
- No processes were stopped by this audit.


---

## 45. 2026-10-01 19:27-19:42 LOOP2 r70 / new balanced ticket

### 45.1 Reported results
- r50/r60: `mean w0.68 a0.38 k29` -> unchanged `disp 0.035790`, `sel -0.028299`, `test -0.028255`, `neg 10/10/9` (the restart-frozen, dominated ticket already audited in §44).
- r70: `mean w0.71 a0.36 k24` verified by `verified_eval`:
  - `disp = 0.035007`
  - `sel = -0.030160`, `conf = -0.030187`, `test = -0.030169`
  - `neg = 10/10/9`
  - `obj = +2.07024`

Both fail formal S4 (`> -0.05`) and the original level `<0.01`; consistency is not 15/15.

### 45.2 New QA-passed ticket
`求放过_loop2_mean_w71_a36_k24_bf_tap_predict_round2.zip` was built at 19:38:55; `qa_loop2.py` confirms 322 rows, matching ids, byte-identical iron, global mean neutralised, only `result.csv`; mean|Δ vs T2| = `0.0865`, inner `7e59f43f...`.

Local comparison:
| candidate | shape | disp | calibrated expectation |
|---|---:|---:|---:|
| `w74a45k16_robust` | -0.0352 | 0.0492 | +0.0015..+0.0025 |
| `loop2_mean_w74_a37_k16` | -0.0329 | 0.0405 | ~+0.0015 |
| `loop2_mean_w71_a36_k24` | -0.0302 | 0.0350 | ~+0.0014 |
| `balanced_w70a40k24` | -0.0302 | 0.0384 | +0.0014 |
| `rally_w67_a28_k26_mae` | -0.0232 | 0.0257 | +0.0011 |

The new ticket is a slightly better-balanced version of W07b/`balanced_w70a40k24`: same shape, lower dispersion. It is not a formal S4 pass and has no official receipt.

### 45.3 Decision
- Formal gate: **0 valid passes; freeze/reject formal submission of LOOP2 tickets = NO; no auto-submission.**
- LOOP2's new ticket can be added to the user's one-receipt options as a **balanced** alternative.
- Continue LOOP2 as-is = **NO**: its `sel + 60*disp` objective over-penalises dispersion, so it keeps tuning the low-shape region and under-ranks candidates like `w0.78 a0.41 k20` (shape -0.0413, disp 0.0458) that may be more valuable under the receipt-calibrated gain. Stop or patch PID 33524 to use a receipt-calibrated objective and persist the global frontier across restarts.
- One optional official receipt remains the user's decision:
  - highest expected: `w74a45k16_robust`;
  - balanced: `loop2_mean_w71_a36_k24` (or `balanced_w70a40k24`);
  - safest: `rally_w67_a28_k26_mae`.
- Official champion: **T2W07b = 96.5130.**
- No processes were stopped by this audit.


---

## 46. 2026-10-01 21:14-21:16 LOOP4 / LOOP2 audit

### 46.1 LOOP4 best candidate
`loop4.py` (PID 14596) searches the validated pool-aug family using the two-receipt criterion `min(gainA,gainB)` from `rank2.py`:
- `gainA = 0.0464*|sel|`
- `gainB = 0.3957*eta*|total|`, `total = sel + delta_base(w)`, `eta` calibrated so W07b reproduces its official -0.00341 s dMAE.
- Admission: `disp <= 0.050`, all fold negative counts >=9, `|conf-sel| <=0.004`, `|test-sel| <=0.004`.

Reported best `w0.76 a0.47 k29 robust` verified via `rank2.ev`:
- `disp = 0.049930`
- `sel = -0.040886`, `conf = -0.040748`, `test = -0.040850`
- `neg = 10/10/9`
- `db = +0.021718`, `total = -0.019168`
- `gainA = 0.001897`, `gainB = 0.001541`, **min gain = 0.00154**

Formal pre-registered gate: fails S4 (`> -0.05`), fails original level (`0.0499 > 0.01`), consistency `10/10/9` not 15/15. Under the receipt-calibrated `rank2` metric it is slightly above W07b (`+0.0014`); for comparison, the trusted aggressive `w74a45k16_robust` gives `gainA=0.00163`, `gainB=0.00130` under the same rank2 calculation. So LOOP4's candidate is a genuinely competitive, higher-shape candidate, but it has **no official receipt and no formal gate pass**.

### 46.2 Ticket status
- Current LOOP4 process reports `tickets 0`; the initial `best` is not automatically ticketed, and it only builds when it improves by `>=2e-4`.
- The earlier LOOP4 process logged a ticket `l4_w73a37k24_mae` (gain 0.00122, dominated by the current best), but no such artifact is present under `Z:\` at check time; it should not be treated as trusted in any case.
- Therefore the current best `w0.76 a0.47 k29 robust` has no QA'd deployment ticket.

### 46.3 LOOP2/LOOP3 low-shape results
- `mean w0.62 a0.21 k8` (reported as LOOP2 r40; actually in `loop3.out.txt`): `disp 0.0208`, `sel -0.01313`, `test -0.01285`, `neg 10/9/9`; formal fail and expected gain ~+0.0006. No action.
- LOOP2 r80 remains the already-audited `mean w0.71 a0.36 k24` (ticket `loop2_mean_w71_a36_k24`, balanced, not formal pass).

### 46.4 Decision
- Formal gate: **0 valid passes; freeze/reject formal submission of all new loop4/loop3/loop2 tickets = NO; no auto-submission.**
- New competitive candidate: `w0.76 a0.47 k29 robust` (LOOP4) is the strongest by the receipt-calibrated `rank2` metric, but it has no ticket and is not a formal S4 pass. If the user wants to consider a receipt, build/QA that ticket and then explicitly authorise one submission.
- `w74a45k16_robust` remains the highest simple-shape trusted candidate; `loop2_mean_w71_a36_k24` remains balanced; `rally_w67_a28_k26_mae` remains safest.
- Continue the proliferating loops as-is = **NO**; stop or patch PID 14596 and the other loop processes, and consolidate on a single receipt-calibrated frontier with persistent state.
- Official champion: **T2W07b = 96.5130.**
- No processes were stopped by this audit.


---

## 47. 2026-10-01 21:41-21:46 LOOP4 plateau / LOOP2 weak frontier

- LOOP4 r48: unchanged `robust w0.76 a0.47 k29`, `min gain 0.00154`, **tickets 0**. This is the same competitive-but-not-formally-passing candidate audited in §46; it still has no QA'd deployment ticket.
- LOOP2/LOOP3 r80: `median w0.60 a0.18 k16` verified:
  - `disp 0.018091`
  - `sel -0.011903`, `conf -0.011547`, `test -0.010363`
  - `neg 10/9/8`
  - Formal S4 fails; consistency is poor (`10/9/8`); expected official gain only ~+0.0006. No action.
- LOOP2 r120: unchanged balanced `mean w0.71 a0.36 k24` (`disp 0.035007`, shape -0.03016), already ticket-built in §45; not a formal pass.
- No new loop4/loop2/loop3 tickets of value; loops are plateauing in low-shape/dispersion regions or waiting for an improvement that has not arrived.

### Decision
- Formal gate: **0 valid passes; freeze/reject formal submission of all new loop tickets = NO; no auto-submission.**
- If the user wants to consider a receipt, the highest-upside unticketed candidate remains LOOP4 `w0.76 a0.47 k29 robust` (`rank2` min gain 0.00154), but it needs a QA'd ticket and explicit authorisation.
- Trusted alternatives: `w74a45k16_robust` (aggressive), `loop2_mean_w71_a36_k24` (balanced), `rally_w67_a28_k26_mae` (safest).
- Continue proliferating loops = **NO**; stop/patch PID 14596 / 40776 / 33464 and consolidate.
- Official champion: **T2W07b = 96.5130.**


---

## 48. 2026-10-02 00:31-00:43 LOOP7 audit

### 48.1 What LOOP7 is doing
`loop7.py` (PID 20292) runs two modes under the `rank2` receipt model:
- mode A: exploit low-`db` region `w .50-.66`, `a .30-.55`, k 24-29; build a ticket on `gain3` improvement.
- mode B: lottery high-shape region `w .72-.90`; build at most 3 tickets with `|sel| >= 0.052` and `disp <= 0.052`.

`gain3 = -50*(0.314*sel + 0.484*db)/126.3738`; it explicitly penalises `db`, the local MAE penalty of the candidate parent `Pw` versus the T2 mixture `P0.5`.

### 48.2 Reported evidence
- r10/r20: `bestA = 0.00167` (no ticket; no candidate beat the threshold).
- r30: mode B lottery hit `w0.89 a0.36 k29 robust`:
  - `disp = 0.047256`
  - `sel = -0.056576`, `conf = -0.056462`, `test = -0.056530`
  - `db = +0.045816`, `total = -0.010760`
  - `neg = 10/10/10`
  - `gain3 = -0.001745` (negative)
  - A ticket was logged (`l7b_w89a36k29_robu`, zip `d0e1cf29...`). At check time only `research	icket_l7b_w89a36k29_robu.csv` is present; **the logged zip is missing**, so the artifact is incomplete.

### 48.3 Verdict on the lottery candidate
- Shape `-0.05658` passes the S4 magnitude bar, and `10/10/10` means all 30 evaluated partitions improve.
- However `disp 0.0473 > 0.01` fails the original level predicate, and `db +0.0458` is a large base-mixture shift: the receipt-calibrated model B is **negative**, meaning this high-`w` lottery candidate likely regresses officially due to the parent shift, despite the shape gain.
- Therefore it is **not a safe S4-style candidate and must not be submitted**. It is not in the curated `SUBMIT_20261001_22.md` shortlist.

### 48.4 Curated shortlist context
`SUBMIT_20261001_22.md` lists QA-passed `ld_*` tickets, including `ld_w76a47k29` (same LOOP4 candidate, now ticketed), `ld_w80a45k29`, `ld_w78a45k29`, `ld_combo6`, plus trusted `w74a45k16_robust`, `balanced_w70a40k24`, `rally_w67_a28_k26_mae`. It recommends batch submission because the platform keeps the best score. No submission was made by this audit; that remains the user's explicit decision.

### 48.5 Decision
- Formal gate: **l7b lottery = reject; freeze/submission = NO; no auto-submission.**
- Continue LOOP7 = **NO**; its B mode produces negative-`gain3` lottery artifacts and one logged zip is missing.
- **Stop or patch PID 20292 = recommended.**
- If the user wants one receipt/batch, use the curated `SUBMIT_20261001_22.md` shortlist and explicitly authorise submission; the highest simple-shape option is `ld_w76a47k29` (expected mean ~0.00172 by model A/B).
- Official champion: **T2W07b = 96.5130.**


---

## 49. 2026-10-02 01:09-01:16 LOOP8 / new-base audit

### 49.1 What LOOP8 is
`loop8.py` retrains a new expert base in the current environment:
- `NEWM6` = mean of 17 retrained `d16` seeds (`research/newpool2/pool`).
- It searches mutated recipes, scores `blend25 = 0.75*NEWM6 + 0.25*variant` MAE on the local fold union, and when it improves by at least 2e-3 s, trains the full model and builds a ticket.
- Deployment recipe used by the ticket builder: `base = 0.75*NEWM6_deploy + 0.25*variant_full`; `P = 0.5*MDV2 + 0.5*base`; `raw = 0.8*P + 0.2*poolmean`; global-mean neutralised to the T2 time column; iron unchanged.

### 49.2 Baseline and improvement
I independently reconstructed the exact local recipe and compared against `T2loc = 0.5*MDV + 0.5*M6`:
- shipped base6 MAE `4.7415`;
- `T2loc` MAE `4.6978`;
- `NEWM6` MAE `4.6686` (`-0.0729` vs base6, `-0.0292` vs T2loc);
- LOOP8 best `blend25` MAE `4.6589` (`-0.0389` vs T2loc).

The exact deployment recipe (m0017) evaluated on the 30-partition protocol versus `T2loc`:
- `sel = -0.04537`, `conf = -0.04531`, `test = -0.04530`
- `neg = 10/10/10` (all 30 folds improve)
- `disp = 0.04357`
- objective `sel + 60*disp = +2.56865`

### 49.3 Gate interpretation
- Literal S4 (time-side correction): mean delta `-0.04537` is slightly above `-0.05` (short by `0.00463 s`), and the original `level<0.01` predicate fails (`disp 0.0436`). So a literal S4 verdict is still **no submission**.
- However, this is a **new base structure/new information candidate**, not a time-side correction. Its dispersion `0.0436` is below the successful W07b receipt (`0.0522`), and it improves all 30 partitions, with a larger local improvement vs T2 than W07b (`-0.0454` vs `-0.0310`). Under the receipt-calibrated transfer intuition it is the strongest untested candidate found so far, potentially `+0.0015..+0.0025` or more; it has **no official receipt**.

### 49.4 Artifact
- `求放过_nb3_m0017_bf_tap_predict_round2.zip` (built 01:06:32, `zip 33822549b721...`, inner `53808eabd3bf...`) and `research/ticket_m0017.csv` exist.
- Basic QA: 322 rows, global mean shift `~0`, iron byte-identical to T2, only `result.csv` in the zip.
- No official receipt; not submitted by this audit.

### 49.5 Decision
- Literal gate: **freeze/submission = NO; no auto-submission.**
- **`nb3_m0017` is the strongest new-base candidate and should be treated as a top option for one user-authorised official receipt**, after a final formal consistency check. It is a different mechanism from the exhausted time-side correction family.
- Continue LOOP8 as-is = **NO**; it is plateauing on tiny variant improvements (`4.6589`), and its local metric does not directly gate the deployment recipe. Stop or patch PID 39604 to run a proper gate around the new base.
- Other active line: `het_ensemble.py` PID 39504 started 01:15; not audited here.
- Trusted older options remain: `ld_w76a47k29`, `w74a45k16_robust`, `balanced_w70a40k24`, `rally_w67_a28_k26_mae`.
- Official champion remains **T2W07b = 96.5130** until a new receipt says otherwise.
- No processes were stopped.


---

## 50. 2026-10-02 01:39-01:45 LOOP8 improved new-base candidate m0051

### 50.1 New evidence
LOOP8 found a new variant `m0051` with `blend25 MAE = 4.6562` (previous best `m0017 = 4.6589`). It built:
- `求放过_nb3_m0051_bf_tap_predict_round2.zip` (01:36:03, zip `7dca8f6a3435...`, inner `7888f681c715...`)
- `research/ticket_m0051.csv`

### 50.2 Independent local audit of the exact deployment recipe
Using the same reconstruction as §49 (`base = 0.75*NEWM6 + 0.25*variant`; `P = 0.5*MDV + 0.5*base`; `raw = 0.8*P + 0.2*poolmean`; train-level neutralised) versus `T2loc = 0.5*MDV + 0.5*M6`:

| variant | blend25 MAE | sel | conf | test | neg | disp | obj |
|---|---:|---:|---:|---:|---|---:|---:|
| m0017 (prior) | 4.6589 | -0.04537 | -0.04531 | -0.04530 | 10/10/10 | 0.04357 | +2.56865 |
| **m0051 (new)** | **4.6562** | **-0.04697** | **-0.04688** | **-0.04688** | **10/10/10** | **0.04216** | **+2.48241** |

- `m0051` improves on `m0017` by `0.0027 s` local MAE and lowers dispersion from `0.04357` to `0.04216`; all 30 partitions still improve.
- Local improvement vs T2loc is `-0.0416 s` (blend25) / `-0.0470 s` (exact recipe), larger than W07b's `-0.0310 s`.
- Basic QA of `ticket_m0051`: 322 rows, global mean shift `~0`, iron byte-identical to T2, only `result.csv`.

### 50.3 Gate interpretation
- Literal S4: mean `-0.04697` is still slightly above the `-0.05` bar (short by `0.00303 s`); original `level < 0.01` fails (`disp 0.04216`).
- This remains a **new base structure/new information** candidate, not a time-side correction. Dispersion is below the successful W07b receipt (`0.0522`), all 30 partitions improve, and the local effect is larger than W07b. It is the strongest untested receipt candidate found so far.
- No official receipt; no submission.

### 50.4 Decision
- Literal gate: **freeze/submission = NO; no auto-submission.**
- **Top candidate for one user-authorised receipt is now `nb3_m0051`**, ahead of `nb3_m0017` and the older trusted shapes, pending final formal consistency check and your explicit authorisation.
- Continue LOOP8 as-is = **NO**; it has plateaued at `4.6562` since it51 and the next rounds (52-61) have not improved. Stop or patch PID 39604.
- Active separate line: `het_ensemble.py` PID 39504, not audited here.
- Official champion remains **T2W07b = 96.5130.**
- No processes were stopped.


---

## 51. 2026-10-02 07:16 final-frontier audit (nb6_final)

### 51.1 Recipe verification
The frozen frontier is `DELIVER_22/nb6_final`, built from:
- `wide7 = 0.6*NN17 + 0.4*mean(ep500, m0017, m0037, m0025, m0008, m0013, m0051)`, with `NN17` = mean of the 17 retrained `d16` seeds;
- `P = 0.25*MDV2 + 0.75*wide7`;
- `pred0 = 0.95*P + 0.05*poolmean29`;
- candidate time `= T2 + s*(pred0 - T2)`, globally mean-neutralised to T2, for `s = 0.75` (`nb6_s75_*`) and `s = 1.00` (`nb6_s100_*`).

I rebuilt both deployment time columns exactly from the full-data component predictions; the reconstructed columns match `ticket_nb6_s75_*` and `ticket_nb6_s100_*` to <1e-10 s. Iron:
- `*_champ` tickets keep the champion iron column byte-identical.
- `*_k175` tickets deliberately use the iron k=1.75 extrapolation column; this is a separate, unproven lever (the earlier k=3.5 receipt was slightly negative, though k=1.75 is the opposite direction).

### 51.2 Independent local evaluation (vs T2loc = 0.5*MDV + 0.5*M6, global-neutralised)
| candidate | local dMAE vs T2loc | fold consistency | max partition shift | notes |
|---|---:|---|---:|---|
| `nb6_s75` | **-0.0511 s** | 10/10/10 | 0.0514 | all 30 partitions improve; dispersion ≈ W07b |
| `nb6_s100` | **-0.0592 s** | 10/9/10 | 0.0685 | larger effect, but one confirmation fold and one test? Not full 30/30; dispersion above W07b |
| `nb2_mix_p20` | ~ -0.0277 s | -- | -- | half retrained / half shipped base + pool; hedge against retraining drift |

The recipe's local raw parent shift is large (`wide7` mean is ~0.18 s below T2loc); deployment and evaluation are globally neutralised, so the effect is shape, not global level.

### 51.3 The expected-score arithmetic is over-optimistic
`write_best_doc.py` uses `gain = 0.1243*dMAE + iron_gain`, producing `96.5187..96.5200`. That slope is **not calibrated to the receipts**:
- W07b receipt: local dMAE ~-0.031 s -> official +0.0014 score, i.e. ~0.045 score per local second, not 0.1243.
- Applying the W07b-calibrated slope to the new candidates gives approximate official expectations:
  - `nb6_s75`: +0.0023 -> ~**96.5139** (plus ~0.001 if iron k175 works);
  - `nb6_s100`: +0.0027 -> ~**96.5143** (plus ~0.001 if iron k175 works);
  - `nb2_mix_p20`: ~+0.0012 -> ~**96.5128**.
- The transfer of the retraining drift is still unproven; the awaited 96.5134 receipt should be used to recalibrate the final submission, not the 0.1243 slope.

### 51.4 Decision
- All loops stopped: continue/switch = **NO further loop activity**.
- Frozen frontier: **`nb6_s75_k175`, `nb6_s100_k175`, `nb2_mix_p20`**; safer iron alternatives are the `*_champ` variants; the independent hedge remains `w74a45k16_robust`.
- **No auto-submission.** The next step is the user's explicit decision, after the awaited 96.5134 receipt calibrates the drift transfer.
- Current expected range under receipt-calibrated arithmetic is ~`96.513-96.514`, not the advertised `96.518-96.520`; treat the higher figure as an uncalibrated optimistic bound.
- Official champion remains **T2W07b = 96.5130** until a new receipt says otherwise.
- No processes were stopped by this audit.


---

## 52. 2026-10-02 13:29 nb8_wide29 audit

### 52.1 Recipe and independent local verification
`nb8` extends the retrained-base line:
- `M29` = mean of 29 retrained `d16` seeds (17 prior + 12 new `320001-320012`).
- `V7` = mean of `v_ep500, m0017, m0037, m0025, m0008, m0013, m0051`.
- `wide29 = 0.6*M29 + 0.4*V7`.
- `P = 0.25*MDV + 0.75*wide29`; `pred0 = 0.95*P + 0.05*poolmean29`.
- candidate `= T2loc + s*(pred0 - T2loc)`, globally neutralised; `s=0.75` / `1.00`.
- `_champ` tickets keep champion iron; `_k175` tickets use iron k=1.75 (separate unproven lever).

Independent reconstruction (2065-row fold union, vs `T2loc = 0.5*MDV + 0.5*M6`):
- M29 MAE `4.6625`; V7 MAE `4.6343`; wide29 MAE `4.6475`; pred0 MAE `4.6370`; T2loc MAE `4.6978`.
- `nb8_s75`: dMAE **-0.05270 s**, neg **10/10/10**, max partition shift **0.05213**.
- `nb8_s100`: dMAE **-0.06134 s**, neg **10/10/10**, max partition shift **0.06951**.

The deployment time columns for the four `DELIVER_22/nb8_wide29` tickets are globally mean-neutralised to T2; basic QA (322 rows, ids, iron unchanged for `_champ`) passes by construction, and the recipe matches the local reconstruction.

### 52.2 Calibration
Using the W07b-calibrated `0.045 score/local-second` slope (not the earlier 0.1243):
- `nb8_s75`: time gain `+0.00237` -> ~`96.5140`; `_k175` would add ~`+0.001` if the iron lever holds.
- `nb8_s100`: time gain `+0.00276` -> ~`96.5144`; `_k175` similarly.
- Honest ceiling with this transfer: ~`96.514-96.516`; leader `96.5299` would require ~4x that transfer, which no receipt supports.
- `nb8_s75` is the risk-adjusted pick: it passes the S4 magnitude (`-0.0527 <= -0.05`), improves **all 30 partitions**, and its max shift `0.0521` matches W07b's successful `0.0522`. `nb8_s100` has a larger effect but max shift `0.0695`, above the W07b-validated level.
- Iron `k175` remains a separate, unproven lever; `_champ` variants keep champion iron.

### 52.3 Killed paths
The 08:45 status kills: real-data row matching (labels random, corr ~0), structure variants (loop9 all failed), classical heterogeneous ensembles, iron alternatives, lag/order features. Do not retry these.

### 52.4 Decision
- All loops stopped; **continue loops = NO**.
- Frontier frozen: `DELIVER_22/nb8_wide29` (`nb8_s75_champ` / `nb8_s75_k175` / `nb8_s100_champ` / `nb8_s100_k175`), plus prior `nb6_final` and hedge `nb2_mix_p20`.
- **No auto-submission.** The next step is the user's explicit authorisation of **one first receipt** to measure drift transfer. Recommended first shot: **`nb8_s75_champ`** (clean transfer measurement, no iron lever), with `nb8_s75_k175` as the iron-lever alternative; then use the receipt to choose the remaining slots.
- Official champion remains **T2W07b = 96.5130** until a new receipt says otherwise.
- No processes were stopped by this audit.


---

## 53. 2026-10-02 14:12 nb10_honest audit (selection-bias-corrected frontier)

### 53.1 What changed
The afternoon work corrected a selection-bias problem:
- The earlier `nb8` used `V7` = mean of 7 chosen loop8 variants; those variants are inconsistent per fold, so `nb8`'s local numbers are optimistic.
- The honest base is `M36` = mean of **36 c8 seeds** (`inner_fraction=0.3`), with **no selection**.
- Trust-region random variants t1-t48 converge at base MAE 4.650-4.651; `c8(36)` gives 4.6518; no further local gain from adding more retrained variants.

### 53.2 Independent local verification
I reconstructed `M36` from `research/cfgpool` and evaluated the exact deployment-style recipe (`P=0.25*MDV+0.75*M36`, `pred0=0.95*P+0.05*poolmean`, candidate `= T2loc + s*(pred0-T2loc)`, globally neutralised) on the 30-partition protocol:

| candidate | local dMAE vs T2loc | fold consistency | max partition shift | calibrated time gain |
|---|---:|---|---:|---:|
| `nb10_s75` | **-0.04974 s** | **10/10/10** | **0.04485** | +0.00224 -> 96.5138 |
| `nb10_s100` | **-0.05819 s** | **10/10/10** | **0.05980** | +0.00262 -> 96.5142 |

- `M36` MAE `4.6518`; `pred0` MAE `4.6394`; `T2loc` MAE `4.6978`.
- Iron `k175` adds ~`+0.001` only if the unproven iron lever holds; `_champ` variants keep champion iron.
- The four tickets in `DELIVER_22/nb10_honest` are built from this honest base. The deployment time columns are globally mean-neutralised; basic QA passes.

Gate interpretation:
- `nb10_s100` passes the S4 magnitude (`-0.05819 <= -0.05`) and all 30 partitions improve; max shift `0.0598` is above W07b’s successful `0.0522` but well below `narrow_c41` (0.081), which failed.
- `nb10_s75` is just short of S4 magnitude by `0.00026 s`, but its max shift `0.0449` is below W07b’s successful level; it is the lowest-risk honest candidate.

### 53.3 Killed paths (do not retry)
- GitHub public solutions: none for the synthetic split.
- Real-data timestamp/row matching: label agreement random, corr ~0.
- Residual boosting (CatBoost on OOF residual): +0.156 worse.
- Structure/config/knob screens, iron alternatives, lag/order features: no gain.
- Earlier V7-based `nb8` local numbers are selection-biased; use `nb10_honest` for transfer measurement.

### 53.4 Decision
- All loops stopped/idle: **continue loops = NO**; no further local gain from retraining-ensemble methods.
- Frontier frozen: `DELIVER_22/nb10_honest` (`nb10_s75_champ`, `nb10_s75_k175`, `nb10_s100_champ`, `nb10_s100_k175`), with prior `nb8`/`nb6`/hedges as backups.
- **No auto-submission.** The next step is one user-authorised official receipt to measure transfer. Recommended first-shot options:
  - **`nb10_s100_champ`** — clean transfer test of the honest base, expected time ~96.5142, no iron lever;
  - **`nb10_s100_k175`** — best honest expected (~96.5152) if iron k175 holds;
  - **`nb10_s75_champ`** — lowest risk (~96.5138), just short of S4 magnitude.
- After the receipt, adapt the remaining slots; do not end on an untested aggressive ticket.
- Official champion remains **T2W07b = 96.5130** until a new receipt says otherwise.
- No processes were stopped.


---

## 54. 2026-10-02 16:08 final-state update: nb10 main bet, bold V18E addendum

### 54.1 FINAL_20261002.md state
- Best honest batch remains `DELIVER_22/nb10_honest` (base = 36 c8 seeds, no selection).
- Local metrics verified: `nb10_s75` dMAE -0.0497 (30/30, maxshift 0.0449) -> calibrated 96.5138; `nb10_s100` dMAE -0.0582 (30/30, maxshift 0.0598) -> calibrated 96.5142; iron k=1.75 adds ~+0.001 only if that lever holds.
- `nb8`/`nb6` V7-based numbers are higher (-0.0613/-0.0633) but selection-biased; they are not the main bet.
- C063 is hash-bound to 96.5076, not 96.5134; the displayed 96.5134 artifact remains unknown. Leader 96.5299; gap 0.0165.
- No submissions made by the assistant; the first submission is the only remaining transfer measurement.

### 54.2 Bold V18E blend addendum (16:00)
- `DELIVER_22/bold_v18e`: `bl18_w40/w50_champ/k175` tickets exist (ticket time columns globally mean-neutralised; basic QA passes; `_champ` iron unchanged, `_k175` uses iron k=1.75).
- Local claim: V18E fold MAE 4.6385 vs honest trust48 4.6507; blending 40-50% V18E gives base 4.6128-4.6153 and candidate dMAE -0.0746..-0.0749 (30/30, lambda=1.0), calibrated +0.0034.
- **Risk:** the V20Y official receipt on the same split was time WMAPE 0.035371 vs T2 0.034711 (V18E worse by ~0.083 min MAE). That is the only observed local-vs-official ranking inversion in this lineage. Treat V18E as a bold branch, not the main bet; do not submit it first.

### 54.3 Decision
- Continue loops = **NO** (local work exhausted; no Z loops running).
- Freeze/submit = **NO** until the user explicitly authorises the first official receipt.
- Main first-shot bet: **`nb10_s100_champ`** (clean honest-base transfer test, calibrated ~96.5142), or `nb10_s100_k175` if the iron k=1.75 lever is accepted.
- Conservative alternative: `nb10_s75_champ` (same 30/30, maxshift 0.0449, calibrated ~96.5138).
- Bold-only slot: `bl18_w50_champ`/`_k175`, only after a strong transfer receipt; known official inversion makes it unsuitable as the first shot.
- Official champion remains **T2W07b = 96.5130**.
- No processes were stopped.


---

## 55. 2026-10-02 16:43 MAX-GREEDY 142-model stack audit

### 55.1 Independent verification
I rebuilt the 142 model columns exactly as in `stack_full.py`, loaded `research/stack_weights.npz`, and reproduced the reported numbers:

- Weights: 142, nonnegative simplex, sum 1.0, **15 nonzero**.
- Stack base MAE **4.5958** (matches).
- `lambda=1.00`: dMAE **-0.10190**, **30/30** folds, maxshift **0.0649**, calibrated time gain `+0.00459`.
- `lambda=1.25`: dMAE **-0.10593**, **29/30** folds, maxshift **0.0811**, calibrated time gain `+0.00477`.
- Tickets `DELIVER_22/stack_greedy` exist; basic QA passes (322 rows, global mean ~0, `_champ` iron byte-identical, `_k175` uses iron k=1.75).
- Top weights are dominated by `m0017/m0025/m0051`, `c8_340059/340072/340003`, all six `v18_*` variants (combined ~0.444), and `t31`.

### 55.2 Risk: highest overfit tier
This is the least transfer-credible candidate built today:
- The 15 nonzero weights are fitted on the **same folds** used to report dMAE; the component set is also selected/fixed after seeing fold performance.
- The stack includes the 7 `V7` loop8 variants (already known fold-selection-biased) and the six `V18E` variants.
- The V18E family has a **negative same-split official receipt** (V20Y time 0.035371 vs T2 0.034711). That is the only observed local-vs-official ranking inversion in this lineage.
- The local dMAE (-0.102) is ~3.3x W07b's (-0.031). Assuming the W07b transfer rate is exactly the right prior, the calibrated `96.5172-96.5173` is an optimistic estimate, not a measured expectation.
- `lambda=1.25` maxshift 0.0811 is at the `narrow_c41` failure dispersion level and has only 29/30 folds; `lambda=1.0` is somewhat safer but still above W07b's successful 0.0522.

### 55.3 Decision
- Continue local loops = **NO** (work exhausted; no Z loops running).
- **Freeze/submit = NO; no auto-submission.**
- **Do not use the stack as the first official receipt.** Use the honest `nb10_s100_champ` first to measure transfer cleanly; if the receipt shows strong transfer, `stack_s100_k175` can be considered as a bold later slot.
- Menu rankings (`stack_*` ~96.5172-96.5173 > `greedy_*` ~96.5160-96.5170 > `bl18_w50` ~96.5165 > `nb10` ~96.5142) are calibrated-local estimates, not official predictions; treat the stack upper end as the lowest-confidence, highest-upside branch.
- Official champion remains **T2W07b = 96.5130** until a new receipt says otherwise.
- No processes were stopped or started.

## 56. 2026-10-02 17:35 STACK2/STACK3 independent audit: honest-weight refits, level, decision

### 56.1 Exact reproduction and ticket QA
- Rebuilt the 171-column stack2 model matrix independently (`Z:\driver\audit_stack2.py`); names match `research/stack2_weights.npz` exactly. SLSQP re-optimised from a uniform start reproduces the saved weights to 6.3e-7; base MAE 4.592161, 18 nonzero, sum 1.0.
- Stack2 level/deltas reproduced: lambda 1.00 dMAE -0.10544 (30/30, maxshift 0.0589); 1.25 -0.11276 (30/30, 0.0736); 1.50 -0.11395 (28/30, 0.0883). T2 local parent MAE 4.697789; official champion remains T2W07b 96.5130.
- Rebuilt the 187-column stack3 matrix (`Z:\driver\audit_stack3.py`): base MAE 4.592087, 19 nonzero; lambda 1.00 dMAE -0.10549 (30/30, maxshift 0.0580); 1.25 -0.11316 (30/30, 0.0725); 1.40 -0.11450 (29/30, 0.0812). t49-t64 add only 0.00007 s base MAE: the stack family is saturated.
- Ticket QA: all stack2/stack3 zips contain only `result.csv`; 322 unique ids in order; time columns reconstructed from saved weights match the inner CSVs to <=5e-11; `_champ` iron matches the champion iron column and `_k175` matches `e0+1.75*(a0-e0)` to <=5e-11; time mean is neutral to T2 to <=2e-12. The artifacts are exactly what the weights say they are.

### 56.2 Same-fold fitting inflates the reported local gain by ~30%
- The published protocol fits one weight vector on all 2065 OOF rows ("train"), then scores it on 30 partitions carved from those same rows. That is same-sample weight selection.
- Honest refit (for each partition, fit the simplex only on its `tr` rows; centre on `tr` against T2; score `va`):
  - stack2 lambda 1.00: **-0.07377** (29/30; buckets -0.07525 / -0.07351 / -0.07255); lambda 1.25: -0.07378 (28/30).
  - stack3 lambda 1.00: **-0.07242** (29/30); lambda 1.25: -0.07240 (28/30).
  - stack2 original-fold holdout (fit 2 dev folds, score the third): **-0.05844** (3/3; folds -0.039 / -0.055 / -0.082).
- So the realistic local dMAE at lambda 1.00 is **-0.058 to -0.074 s**, not -0.105. At the W07b-calibrated 0.045 score/s slope this is **+0.0026 to +0.0033**, before any family-transfer inversion, not +0.0047 to +0.0051.

### 56.3 The remaining gain is concentrated in the one family with a negative official receipt
- Stack2 nonzero weight: V18 0.4646 (6 models), V7 loop8 0.2161 (3), kit29 0.1299 (3), c8 0.0712, trust-t 0.1087, d16 0.0095. Stack3: V18 0.4620, V7 0.1786, kit29 0.1426, c8 0.0829, trust-t 0.1337.
- Honest refit using **only** the six V18 variants: stack2 and stack3 both **-0.05952** (26/30, lambda 1.00); the V18 family alone is ~80% of the honest full-stack gain.
- Removing V18 under the honest per-partition refit: stack2 **-0.03342** (22/30), stack3 **-0.03448** (24/30) at lambda 1.00; lambda 1.25 collapses to -0.01564 / -0.01710 (18/30). Fixed-weight V18-removal is also weaker and raises maxshift to 0.093-0.104.
- V18 is exactly the family with the only known same-split local->official inversion: V18E time 0.035371 vs T2 0.034711 (+0.000660 WMAPE, ~+0.083 s MAE) while local folds ranked it better. Stack2/3 carry 46% V18 weight.
- Another 13-14% comes from the 29 kit members; these trace to the T5_union29/A4 kits whose official time receipts were 0.034763 and 0.034732, both worse than T2 0.034711. The 18-22% V7 weight is the known fold-selection-biased loop8 family. Thus 77-82% of stack weight is in families with a known negative official receipt or known selection bias; the rest is newly retrained but same-fold-selected t/c8/d models.
- Level check: lambda 1.00 maxshift 0.058 is near the W07b successful 0.052; lambda 1.25 maxshift 0.073 is in the narrow_c41 failure neighbourhood (0.081). If a stack ticket is used, use lambda 1.00.

### 56.4 Decision (advisory only; nothing submitted)
- **Freeze the stack branch.** Stack2 -> stack3 gained only 0.00007 s base MAE; t49-t64 changed nothing material. Do not build a stack4 seed sweep.
- **Switch the first-receipt recommendation back to `nb10_s100_champ`** (honest retrained-base; local dMAE -0.0582, 30/30, maxshift 0.0598, calibrated +0.0026). The first receipt should measure local->official transfer on a mechanism that is neither the known-inverted V18 family nor the already-negative kit families.
- **If the user's greed instruction makes a stack the first shot**, the least-bad choice is `stack3_s100_champ` or `stack2_s100_champ`: lambda 1.00, champion iron, maxshift ~0.058, honest expected local gain ~-0.072 to -0.074. Do **not** choose s125 (amplifies the V18 direction and maxshift to ~0.073) and do **not** choose k175 first (unproven iron lever confounds the transfer reading; official k=3.5 was slightly negative).
- No auto-submission. Official champion remains T2W07b = 96.5130 until a new receipt. The external `D:\AI+钢铁2` runner daemon was left untouched.
## 57. 2026-10-02 18:35 UNC extreme-stack audit: same-sample only, unstable out-of-sample, do not submit

### 57.1 Reproduction and ticket QA
- Rebuilt the 187-column A independently (`Z:\research\stack3_A.npz`); names match `research/unc_weights.npz`. Saved base MAE **4.561918** (claim 4.5619); sum(w)=0.9989636, not 1.0; deploy uses 186 of 187 weights (|w|>1e-4); L1 norm 3.7069; min -0.06280, max +0.10455.
- Claims reproduced exactly: lambda 1.00 dMAE **-0.13793** (30/30, maxshift **0.0764**); lambda 1.25 **-0.14312** (30/30, maxshift **0.0955**).
- All four tickets QA exact: 322 unique ids in order, only `result.csv`, time matches reconstruction to <=5e-11, `_champ` iron byte-identical, `_k175` matches `e0+1.75*(a0-e0)`, time means neutral to T2 to <=2e-12. Full-test mean|T-T2| = 0.4566 (s100) / 0.5708 (s125).

### 57.2 The stated objective is not the one behind the saved vector
- Under the exact reconstructed A, the saved vector is not KKT-consistent with `LAD + 1e-3*||w||^2`: a proper optimiser reaches in-sample MAE **4.32** (sum=1, L1 65) or **4.29** (no constraint, L1 120), versus the saved 4.562 with L1 only 3.71. The saved weight scale instead matches an L1/LAD penalty around **alpha ~= 0.008**.
- Deployment also never divides by sum(w), so the tickets mix weights summing to 0.99896, not exactly a unit combination (small, but a QA deviation from a stack).
- The reported -0.138 is entirely same-sample: 187 weights fitted on all 2065 OOF rows, then scored on 30 partitions cut from those same rows. Gross/net leverage L1/|sum| = **3.71x**, with 62.5% net V18 long, 15.1% V7, 11.1% kit, 19.4% trust-t, and -17.7% d16 / mixed negative kit-c8 corrections.

### 57.3 Honest refits collapse
- No-ridge unconstrained per-partition refit (fit tr, score va): **+0.377 s** (0/30); original-fold **+9.12 s** (0/3); train L1 >100.
- Stated `LAD + 1e-3*L2`, sum=1: **+0.278 s** (0/30, 0/30 converged; train L1 72.9).
- L1-regularised LAD at the scale of the saved vector (QuantileRegressor alpha=0.008): 30-partition **-0.026 s** (20/30) but original-fold **+0.044 s** (1/3); alpha=0.004: 30-partition **+0.032 s** (10/30), original-fold **+0.452 s** (0/3).
- Heavier L2 alpha=0.1 (sum=1): 30-partition -0.038 s (24/30) - still below stack2/stack3 honest -0.072/-0.073 and not out-of-fold validated.
- Conclusion: no fair weight-fitting protocol preserves the claimed gain; the unc branch has no transfer evidence.

### 57.4 Decision (advisory; no auto-submission)
- **Freeze the UNC branch. Do not submit any `unc_*` ticket.**
- Its level shifts (0.0764 / 0.0955) exceed the only successful envelope (W07b 0.0522; narrow_c41 failed ~0.081), and its 62.5% net V18 exposure is the known official inversion. The ~96.5199 ladder top is a same-sample estimate, not a transfer estimate.
- First-receipt recommendation remains `nb10_s100_champ`. If a greedy first shot is required, use `stack3_s100_champ` or `stack2_s100_champ` (lambda 1.00, champion iron), not unc/s125/k175.
- Official champion remains T2W07b = 96.5130 until a new receipt.
## 58. 2026-10-02 19:50 audit of DECISION_22.md submission-order options

A new decision table appeared at 19:16. Its Option A/B/C include `unc_*` and s125 tickets. Corrected audit:

- **Remove all `unc_*` tickets from A/B/C.** UNC is same-sample only: base 4.561918; honest refits collapse (no-ridge +0.377 s 0/30; stated ridge-1e-3 +0.278 s 0/30; matching-scale L1 held-out folds +0.044 s 1/3). Maxshift 0.0764/0.0955 exceeds the known successful envelope. Its ~96.5199 is not a transfer estimate.
- **Prefer s100 over s125.** Honest per-partition refits give no additional gain from the 1.25x overshoot (stack3 lambda 1.00 -0.07242 vs lambda 1.25 -0.07240; stack2 -0.07377 vs -0.07378), while s125 raises maxshift (0.0580 -> 0.0725). The s125 edge in the table (-0.113 vs -0.105) is in-sample overshoot.
- **Corrected measured escalation (advisory):**
  1. `nb10_s100_champ` -> measures transfer.
  2. If receipt >= 96.5150: `stack3_s100_k175` (or `stack3_s100_champ` if isolating iron); if 96.5140-96.5150: `stack3_s100_champ`; if < 96.5140: stop escalating.
  3. Last: resubmit the best-scoring ticket of the day; never end on a loser.
- **Corrected greedy order:** `nb10_s100_champ` -> `stack3_s100_champ` -> `stack3_s100_k175` (or best of day). Never unc/s125.
- **Single-slot option:** `nb10_s100_champ` for clean transfer measurement; if the user's greed instruction requires maximum non-UNC expected value, `stack3_s100_k175`, accepting the V18-inversion risk and the unproven iron k=1.75 lever.
- Stack3/stack2 expectations remain optimistic local estimates: honest local ~-0.072 s -> calibrated +0.0033 before transfer/V18 risk; +0.001 iron is unproven (official k=3.5 was slightly negative).
- No auto-submission; official champion remains T2W07b 96.5130.
## 59. 2026-10-02 21:50 RSI loop + Optuna HPO status and decision

### 59.1 RSI loop
- `Z:\driver\rsi_loop.py` is running (PID 36164). Baseline is `trust64` (mean of t1..t64): dMAE **-0.06006**, maxshift **0.0641**.
- Iteration 12 (axis `seed`, base recipe with seed 600012) recorded dMAE **-0.06638**, maxshift 0.0641, reward +0.00632, and saved full prediction `Z:\research\rsi\pred_12.npz`. **No ticket was built.**
- Audit: the candidate is a fixed-weight blend `0.95*(0.25*MDV + 0.75*(0.5*trust64 + 0.5*v)) + 0.05*POOLM`, so there is no same-fold weight fitting. But it was selected as the maximum over 13 iterations (only 3 seed draws) on the same 30 partitions; it is a single ex-post selected seed. The apparent +0.00632 reward is therefore a seed/selection-bias estimate, not a new-mechanism result.
- Code QA: `rsi_loop.py` never builds tickets; it only writes `pred_N.npz`. The `TICK` directory is created but unused. Its full prediction has iron mean 528.83 vs shipped champion iron 534.20, so any future ticket must use the champion iron column and re-check ids/mean neutralisation.
- Decision: **continue the RSI loop, but freeze it12 as a submission candidate.** It should not become a ticket until (a) the seed gain is reproduced on a held-out selection split, (b) it repeats across independent seeds, and (c) level/ticket QA passes. The strict level gate is still unmet (0.0641 > 0.01).

### 59.2 Optuna deep HPO
- 4 workers + controller running, shared `Z:\research\optuna_recipe.db`; 63 trials so far; best 4.66045 (trial 27) versus c8 baseline 4.6518: **still worse**, no candidate.
- Objective is a single seed per trial; even if it later beats 4.6518, it needs multi-seed confirmation and honest partition/level checks before any ticket. Continue running; no freeze yet.

### 59.3 Other
- `nextwave_tta` log: TTA worsens all three dev folds (dev0 +0.00327, dev1 +0.00259, dev2 +0.00533) -> do not use.
- Frozen tickets (nb10/stack2/stack3/unc ladder) are unchanged; official champion remains T2W07b 96.5130.
- **No auto-submission. No running process was started or stopped by this audit.**
## 60. 2026-10-02 22:20 RSI it27 frontier, Optuna update, selection-bias control

### 60.1 New state
- RSI loop still running (43 iterations by 22:16). Frontier improved at **it27** (`quant` axis): dMAE **-0.06886**, maxshift **0.0655**; full prediction saved as `Z:\research\rsi\pred_27.npz`. The previous frontier was it12 (-0.06638). **No ticket exists.**
- Optuna now has 142 trials; best **4.65244** versus c8 baseline 4.6518: still slightly worse. No candidate.
- Frozen tickets (nb10/stack2/stack3/unc ladder) and `RECEIPTS.md` unchanged: official champion T2W07b 96.5130.

### 60.2 Selection-bias control on the existing 64 seeds
Same candidate blend as `rsi_loop.py`, base = trust64:
- Best single seed selected on all 2065 rows: seed #28, full gain **-0.00603 s** vs base.
- Select the best seed on a random half of the rows and evaluate on the other half (500 splits): mean holdout gain **+0.00904 s** (worse than base), median **+0.00720 s**; only 50/500 splits negative. 5-95% range: -0.0015..+0.0262.
- So a max-over-candidates improvement of order 0.006-0.009 s over base is not expected to survive a row holdout. RSI it27's -0.00880 s over base lies inside that selection-bias range.

### 60.3 Decision
- **Continue** RSI and Optuna; no process action.
- **Freeze it12/it27 as candidates.** Do not build a ticket from the RSI frontier until (a) it is selected on a row/seed holdout rather than on all rows, (b) the gain repeats across independent seeds/configs, and (c) level/ticket QA passes. Maxshift 0.0655 still exceeds the strict 0.01 level predicate.
- HPO remains below c8; continue.
- **No auto-submission.**
## 61. 2026-10-02 23:20 RSI plateau + first Optuna improvement (single seed, not yet confirmed)

### 61.1 RSI
- 105 iterations; frontier unchanged at it27 **-0.06886 / maxshift 0.0655** for ~78 iterations. `pred_12` and `pred_27` remain the only saved candidates; **no ticket** and no ticket builder. The half-row selection control (mean held-out +0.00904) still applies.

### 61.2 Optuna
- 310 valued trials; best is trial 259: **4.6495038** with `width=24, depth=3, lr=4.27e-4, wd=3.42e-3, aux=0.239, batch=256, epochs=700, patience=60, inner=0.2538, quantiles=05_50_95`, versus the stated c8 baseline 4.6518: a **-0.0023** improvement.
- The top of the study is a coherent cluster (4.6495, 4.6524, 4.6536, 4.6563, 4.6579, ... all width24/depth3/q05_50_95), which is at least consistent with a real configuration region.
- But the best is a single seed/trial chosen from 310; the top margin (-0.0023) is well inside the seed noise observed in the existing pools (single-seed c8/d16 fold-MAE std ~0.033). An attempted 3-seed independent check timed out under 5-worker CPU contention, so multi-seed confirmation is still pending.

### 61.3 Decision
- Continue RSI and Optuna; no process action.
- Do not build/validate an Optuna candidate ticket until (a) the best recipe's multi-seed mean reproduces a meaningful gain over c8, and (b) the standard T2/fold-protocol candidate + level audit is run. No auto-submission.
- Frozen tickets and official champion (T2W07b 96.5130) unchanged.
## 62. 2026-10-03 00:00 FREEZE STATE: all loops stopped, Optuna best rejected, RSI frontiers frozen

### 62.1 Process/state verification
- `Get-CimInstance Win32_Process` shows **no RSI/Optuna workers running**. `rsi_loop.out.txt` and `rsi_loop2.out.txt` both end at ~23:31; the INBOX records that all work was stopped at the user's request. No RSI tickets exist in `DELIVER_22\rsi` or `rsi2`.
- `RECEIPTS.md` unchanged: official champion remains **T2W07b = 96.5130**. No submissions.
- Top-5 delivered hashes verified: unc_s125_k175 `15d2609681a86dc9`, unc_s100_k175 `1f30bb8b6b594026`, stack3_s125_k175 `ba0ebcbef1a4f0ba`, stack2_s125_k175 `59bd622175605471`, stack_s125_k175 `cb5a01448a571cee`.

### 62.2 Optuna noise check
- The single-seed best (4.6495) did **not replicate**: 12-seed mean of that config = **4.6547**, worse than c8_36 4.6518 and trust64 4.6493. The single-seed objective is noise-dominated; no Optuna candidate is eligible for a ticket. Any future Optuna best must be validated with >=6-seed mean first.

### 62.3 RSI final frontiers
- rsi1 stopped at it106: dMAE **-0.07193**, maxshift **0.0603** (`research/rsi/pred_106.npz`); it12/it27 earlier.
- rsi2 stopped at it2: dMAE **-0.07009**, maxshift **0.0731** (`research/rsi2/pred_2.npz`).
- Both are **no-ticket** candidates. Their fixed-mix metric is not the frozen stack ladder.
- Selection-bias audit on rsi2 using its saved per-iteration fold arrays: full-data pick it2 gain -0.01003, but selecting the best iteration on a random row-half and scoring the other half gives **mean +0.00486** (worse than base, 222/500 negative). it2 is an outlier across its own iterations; rsi1's frontier is likewise an extreme selected iteration. Freeze both.

### 62.4 Decision
- **Freeze all research loops and candidate building.** No new tickets, no submissions; first-receipt options remain the corrected `DECISION_22.md` set (`nb10_s100_champ` first; greedy first shot `stack3_s100_champ`/`stack2_s100_champ`, never unc/s125).
- Any future Optuna work must use a >=6-seed mean; any RSI work must select on a row/seed holdout, not on all rows.
- Official champion T2W07b 96.5130; **no auto-submission**.
## 63. 2026-10-03 00:20 NEW OFFICIAL RECEIPTS: E235 96.5136; greedy/stack/unc dead; switch to iron-first plan

### 63.1 Verified official state
- **New official best: E235_WarmExpertSharpness_FullRefit = 96.5136** (iron 0.035057 / time 0.034671). Asset verified: `D:\AI+钢铁2\research\20261002_until22\user_requested_E235\package\...zip`, zip sha256 `010e0e6acd4cf612...`, inner csv sha256 `0208ac203b37fc...`, 322 rows, ids in order, iron byte-equal to T2.
- E217_CorrectedPooledControl = 96.5084 (iron 0.035057 / time 0.034776; zip `6a068fc8...`, csv `f3eaefc9...`).
- Our unc_s125_k175 = **96.4922** (iron 0.035066 / time 0.035090): official regression while local dMAE was -0.1431 -> the negative-weight greedy family is structurally inverted, not unlucky.
- W07b restore asset verified: `D:\AI+钢铁1\RESTORE\求放过_bf_tap_predict_round2.zip`, zip sha256 `7a73bdc3d2eac5054c211b63998e36b115f086b2364cd67c9bf45af7bfd7cd1b`, 96.5130 fallback.
- Leader (last screenshot) 96.5361; our gap = 0.0225.

### 63.2 Level / transfer check
- E235 ticket vs T2: time mean shift -0.1260 s, mean|delta| 0.3078, rms 0.4071; W07b: +0.0087 / 0.1919 / 0.2542. Iron columns are byte-equal to T2 for both.
- Official transfer law from 7 receipts: local |dMAE| >= 0.025 s has gone 0-for-6 (regression or zero). Only small anchored perturbations (W07b local ~-0.017, E235 local ~-0.0022/-0.0087) transferred positively. E235 is the first new-mechanism full refit to transfer.

### 63.3 Decision
- **Freeze all `Z:\DELIVER_22\**` greedy/stack/unc/nb10 tickets. They are obsolete: their local ranking is not merely optimistic, it is inverted at the top.** Do not submit any of them.
- **Immediate user/platform action:** the platform counts the LAST submission. Ensure it is **E235 96.5136**, not E217 (96.5084) or unc (96.4922). If the last submission is anything else, re-submit the verified E235 package; fallback is the verified W07b restore zip (96.5130). Assistant does not auto-submit.
- **Switch research direction to the DIAGNOSIS_20261003 plan when/if the user restarts work:**
  1. **Iron column first** (50% of score, frozen at 0.035057 for 6 days): retrain with quantile/median loss under 20 random 80/20 repeats grouped by spout; accept only if >=18/20 better and mean improvement >=0.3 s (about 1.5%).
  2. **Time column:** only decorrelated residual predictions (corr with W07 residuals <0.9, own MAE <= W07+0.05 s); accept only >=18/20 in repeated 50/50 blends.
  3. **Discipline:** any candidate with local |dMAE| >=0.025 s or fit-set-improves/selection-set-worsens is rejected; official receipts are records only, never fitted; last submission must always be the best known package.
- All Optuna/RSI loops remain stopped per user request; no processes restarted. No auto-submission.
## 64. 2026-10-03 01:20 DEEPDIVE update: iron/decorrelation closed; fresh-retrain union is the only remaining day-probe

- `DEEPDIVE_IRON_DECORR_20261003.md` (01:05) reports:
  * **Iron arm closed/falsified:** incumbent OOF iron MAE 19.77-20.32 s beats every freshly trained model by ~20%; all blends hurt; no usable cross-fold level correction; even a loose noise-floor bound leaves <=3% theoretical gain. Do not spend further time on iron retraining/correction.
  * **Naive decorrelation closed:** the 29-expert family is internally saturated (residual corr 0.929-0.991; best least-correlated 50/50 pair gains <=0.009 s); fresh structurally different models are decorrelated (rho 0.23-0.83) but 40%+ worse and their blends flip sign across folds. No profitable (strength, decorrelation) point exists.
- **Only remaining local finding:** fresh retrained family union (37 seeds, equal-weight mean) has OOF MAE **4.6564** (-0.0414 vs T2); `0.75*T2 + 0.25*UNION` gives **4.6493** (-0.0485), with dev1 -0.067, dev2 -0.064, dev0 +0.011 (2/3 folds positive); residual corr with M6 +0.98, i.e. a stronger version of the same signal, not a new error source.
- Honest expectation for a deployment ticket: local -0.041 s -> at best +0.016 if transfer were 1:1, but retrain-class precedent (T1 -> T2) is only +0.0022..+0.0027, so expectation is **-0.003 .. +0.010, median ~+0.002**.
- **Decision:** freeze iron/decorrelation work. The fresh-retrain union may be used only as an optional **day probe**, never as the last submission; the platform's last submission must remain **E235 = 96.5136** (or a verified better artifact). No auto-submission; all loops remain stopped.
## 65. 2026-10-03 01:50 RETRAINPOOL ticket audit (external build; probe only, hard-rule fail)

- A new ticket appeared at 01:46 despite the stop state: `Z:\求放过_RETRAINPOOL_bf_tap_predict_round2.zip` (zip `452f39b2...`, inner `183833b8...`), built by `Z:\driver\build_retrainpool.py`. It has 322 rows, ids in order vs E235/T2, iron byte-identical, and only `result.csv`.
- It is anchored to the **E235** time-column mean (meanD = 0). Level vs E235: mean|D| **0.5195**, **rms 0.6629**, max 2.09. Vs T2: meanD -0.1260, mean|D| 0.5780, rms 0.7543.
- Local build evidence: equal-weight mean of 125 OOF arrays selected by `<= M6+0.05` gives OOF MAE **4.6542** vs M6 4.7415 and T2 4.6978 (-0.0436 vs T2). This is a real fresh-retrain pool effect, not a weight fit.
- `select_holdout` shows no selection edge: top-k selections on one fold are comparable to a random-12 control on held-out folds (dev0 select top12 4.5502 vs random-12 4.5489; dev1 4.7453 vs 4.7516; dev2 4.6977 vs 4.6875). The gain comes from using the broad fresh pool, not from selected experts.
- Hard-rule check: the new rms veto (>=0.55 reject) applies. RETRAINPOOL rms vs E235 is 0.663, so it is a **rejected deployed redistributor**, consistent with E217 (rms 0.520, -0.0033) and unc (rms 0.731, -0.0190). It may only be used as a day probe if a slot would otherwise be unused, and **never as the last submission**.
- The last submission must remain **E235 = 96.5136** (or a verified better artifact). No auto-submission; all decision files get the same warning.
## 66. 2026-10-03 02:20 RETRAINPOOL round-2 audit: W75 is the best risk-adjusted probe; never last

### 66.1 Artifacts verified
`RETRAINPOOL_20261003.md` and four probe tickets were produced at 01:47. All four QA clean: 322 rows, ids in T2 order, iron byte-identical to T2/E235, only `result.csv`, and global mean equal to the E235 mean.

| ticket | local gain vs T2 | deploy rms vs E235 | zip16 | inner16 |
|---|---:|---:|---|---|
| RETRAINPOOL_W75 | -0.0253 | **0.1657** | e28bc3b17956e016 | d753c90cab331537 |
| RETRAINPOOL_HALF | -0.0429 | 0.3315 | 34aa9aeaa3d6c499 | c67cd26488add6ed |
| RETRAINPOOL_W25 | -0.0489 | 0.4972 | edef6bce3d59ba10 | 305b64f847580b92 |
| RETRAINPOOL | -0.0435 | 0.6629 | 9b63939c21b20156 | 183833b83d2594a9 |

### 66.2 Evidence update
- Round 2 corrects round 1: iron is now genuinely closed (learning-curve test: 2065-row CatBoost still 2.7 s/13% worse than the incumbent; curve flattening; blends hurt).
- Decorrelation: the frontier is wider than the 29-kit family (346 pairs <0.90) but no **strong and decorrelated** partner exists; least-correlated partners are 40%+ weaker and blend gains are marginal.
- The real finding is a **population effect**: a random 12 of the fresh retrained experts equals a cherry-picked top-12 on held-out folds; the ~0.07-0.09 s advantage over M6 comes from the whole retrained population, not selection. This is the strongest legitimate local evidence produced.
- Honest expectation: W75 ~ +0.002..+0.005 (tail -0.005); HALF/W25/base are aggressive redistributors with rms 0.33/0.50/0.66 vs the 0.55 hard-veto line.

### 66.3 Decision
- **W75 is the only recommended probe** if the user chooses to spend a non-last slot. It is a small perturbation around E235 (rms 0.166) and is not a fold-selected stack.
- HALF is medium-risk; W25/base are aggressive/hard-reject (base rms 0.663 > 0.55). Do not use any as the day's last submission.
- Last submission must remain **E235 = 96.5136**. No auto-submission; all automation remains stopped.
## 67. 2026-10-03 06:20 RETRAINPOOL_SPOUT audit (new aggressive probe)

- New ticket at 05:47: `求放过_RETRAINPOOL_SPOUT_bf_tap_predict_round2.zip`, zip `e83ce2ef0f2ea070...`, inner `2620b4bf80da17c2...`. QA clean: 322 rows, ids in order, iron byte-identical to E235/T2, only `result.csv`, mean anchored to E235.
- Deployment level vs E235: meanD 0, mean|D| **0.2841**, **rms 0.4671**, max 1.975. (vs T2: meanD -0.126, rms 0.596.) This is below the 0.55 hard-veto line but well above W75's 0.166.
- Local evidence: `RETRAINPOOL_SPOUT` = pool column on spout1, T2 column on spout2. OOF MAE **4.6421** (-0.0557 vs T2loc); per fold dev0 -0.009, dev1 -0.058, dev2 -0.100 (**3/3 positive**). Spout1 (n=1014) pool gain -0.1134 CI [-0.180,-0.049]; spout2 (n=1051) +0.0242 CI [-0.044,+0.091] — no harm, no measured gain; test spout mix matches OOF.
- Assessment: the gain is genuinely all in spout1; the spout2 routing is a do-no-harm choice, not a measured improvement. The rms 0.467 makes this an **aggressive** probe, not the safest. Historical retrain-class positives (T1->T2 +0.0022, E235 +0.0020) were small-shape changes; SPOUT's shape change is larger.
- Decision: **W75 remains the best risk-adjusted probe**; SPOUT is the aggressive alternative if the user wants higher variance and accepts an unverified spout-generalization assumption. HALF/W25/base remain medium/aggressive/hard-reject. Never leave SPOUT or any probe as the day's last submission; **last must be E235 = 96.5136**. No auto-submission.
## 68. 2026-10-03 12:50 SUBMIT_LIST + cloud-archive audit; scoring-rule ambiguity flagged

### 68.1 SUBMIT_LIST_20261003.md
- A curated six-file list was generated: E235 (#0), RETRAINPOOL_SPOUT (#1), RETRAINPOOL_W75 (#2), RETRAINPOOL_HALF (#3), RETRAINPOOL_W25 (#4), RETRAINPOOL (#5). All rows=322; listed hashes match the verified files:
  E235 `010e0e6a...`; SPOUT `e83ce2ef...`; W75 `e28bc3b1...`; HALF `34aa9aea...`; W25 `edef6bce...`; POOL `9b63939c...`.
- The file's title says **"platform takes the highest score, no downside risk"**. That contradicts the earlier operating assumption that **the last submission counts**. This must be confirmed before using the list:
  * If the platform truly takes the highest score: the probes are free information shots; E235 remains the score floor. Recommended subset = W75 (best risk-adjusted) and optionally SPOUT (aggressive); HALF/W25/POOL are lower-value/hard-reject on our rms rule and should be skipped unless the user explicitly wants more probes.
  * If the last submission counts: the list order is wrong — E235 must be last, probes must never be the final submission.
- The assistant has not submitted anything and will not auto-submit.

### 68.2 Cloud archive review
- The cloud "96.5134" label on the C063 package is a mislabel: it is byte-identical to `D:\AI+钢铁2\...\01_C063_Bilinear\...zip`, whose hash-bound official receipt is **96.5076** (time 0.034791). The true 96.5134 artifact remains unknown.
- New cloud families (Codex1/Codex2) have OOF MAE 4.671-4.684 vs T2loc 4.6978 (local gains -0.014..-0.027) but residual correlations 0.992-0.998; none beats E235 and none is a decorrelated partner. No new deliverable.
- Cloud GP / FULLV16 results remain below W07 or unverified; no file in the cloud archive is better than E235 96.5136.

### 68.3 Current decision
- Official best remains **E235 = 96.5136**; fallback W07b restore = 96.5130.
- Optional probes: W75 first, SPOUT second; order/E235-last depends on the scoring rule above. No auto-submission.
## 69. 2026-10-03 13:20 Dream-RSI v3/v3.1 attempted; crashed before any honest holdout

- `dream_engine_v3.py` and `dream_engine_v31.py` were started around 12:52-13:14 and are **not running now**. Logs show repeated crashes:
  * v3: `util()` surrogate matmul dimension mismatch.
  * v3.1: ran seeds 0-2 then crashed in `repair()`/`crossover()` with `min_epochs=None` (TypeError).
- v3.1 defines a **689-row honest holdout** (`HOLD`) outside all dev folds, but the script never actually evaluates it (no `HOLD` usage after definition; crash occurred before any final check). No `elites31.json` was written.
- Its best observed run is seed2, which is the known Optuna best config (width24/depth3/q05_50_95), mean **4.7031** vs parent 4.7414. That config already failed multi-seed replication (12-seed mean 4.6547 vs c8 4.6518/trust64 4.6493); this single run is not new evidence.
- Decision: **freeze the Dream-RSI v3 branch; do not restart** until (a) the crossover/repair bugs are fixed and (b) the 689-row holdout evaluation is actually implemented and run before any candidate/ticket claim. No submission.
- The external GPU breakthrough driver (`gpu_breakthrough_20261003`) is not part of this workspace's decision and was not touched.
## 70. 2026-10-03 13:50 Dream-RSI v3.1 is running again; holdout pending; control-bias warning

- After the earlier crashes, `dream_engine_v31.py 60 2000` was restarted externally and is **currently running** (PID 32628, started 13:25); `_run_after_engine.py` (PID 44668) is waiting to run `dream_holdout.py` when the engine prints TOP.
- `run34.log` currently at t=24: the best remains the manual **seed2** genome (`5eb161c03586`, known Optuna config) at reward 4.7031. Mutations/crossovers land 4.70-4.88 (many invalid 9.9); **none has beaten seed2**. So the search has not discovered a new candidate yet.
- Planned honest holdout (`dream_holdout.py`): retrain top-3 engine genomes plus controls on the 2065 DEV rows, score the 689 HOLD rows never used in this run. Warning: its control set uses only `seed0`/`seed1`, **excluding seed2**; therefore a win vs controls would not prove engine discovery. A valid claim needs the candidate to beat **seed2** on the holdout (and then the standard T2/W07 candidate/level protocol), not merely the weaker controls.
- Decision: monitor only; no ticket, no submission. Freeze the branch until the holdout shows an engine-discovered genome beating seed2 on the 689-row holdout and then passes the usual candidate/level audit.
## 71. 2026-10-03 14:15 Dream-RSI v3.1 finished: no engine discovery; manual seed2 config generalizes vs base control on 689-row holdout

- The engine hit its time cap at 13:59, holdout ran at 14:01, bagged apples-to-apples at 14:10. No processes remain from this run.
- Holdout (689 rows never used by the run):
  * `best0` = **manual seed2 genome** (`5eb161c03586`, the known Optuna config): **4.5679**
  * `best1`/`best2` = engine-discovered genomes: **4.7017** each
  * controls seed0/seed1: 4.8559 / 4.7698
- Bagged 8 seeds: engine best (manual seed2) **4.5808** vs base control **4.6048** -> **-0.0240 s** on the untouched holdout. But:
  * The winner is a **manually inserted seed** (known Optuna best), not an engine discovery; the actual engine-discovered genomes are 4.7017, clearly worse.
  * The control is the base recipe only; there is **no comparison against T2/E235, c8/trust64, or the RETRAINPOOL pool** on the same holdout. A -0.024 vs base does not establish a new official candidate.
- Conclusion: the RSI search produced **no new winner**; the only positive is independent holdout support for the already-known Optuna genome vs base control. No ticket, no submission. If followed up, the seed2 genome must be compared head-to-head with T2/E235 and RETRAINPOOL on a common holdout and then pass the standard level/ticket audit before any claim.
## 72. 2026-10-03 14:50 Dream engine OOF comparison: 4.6567 vs RETRAINPOOL 4.6542 -> no new candidate

- `dream_oof_engine.py` finished at 14:40. The engine recipe (`5eb161c03586`, the manual Optuna best) was bagged over 8 seeds on the standard 3-fold protocol (2065 rows):
  * engine bagged OOF MAE **4.6567**
  * T2loc 4.6978 | M6 4.7415 | MDV 4.7721 | MEM-mean 4.7039 | **RETRAINPOOL 4.6542**
  * per fold: dev0 engine 4.8860 vs T2loc 4.8628 (**worse by +0.023**); dev1 4.4585 vs 4.5452 (-0.087); dev2 4.6252 vs 4.6852 (-0.060).
- So the engine recipe beats T2loc, but is **slightly worse than the existing RETRAINPOOL pool** (4.6542) and has the same dev0 weakness. The dramatic holdout result was single-seed luck; bagged apples-to-apples was only -0.024 vs base control.
- The RSI search itself discovered nothing better than its manual seed; the manual seed recipe is no better than the existing retrain pool. **No new candidate, no ticket; freeze Dream-RSI.**
- Official best remains E235 96.5136; no auto-submission.
## 73. 2026-10-03 15:50 Dream-RSI v4 complementary search running; no pool improvement yet

- A new external run `dream_engine_v4.py 40 2100` started at 15:40 (PID 27356). Its objective is **complementary**: reward = `best_blend(candidate, RETRAINPOOL) - pool_mean`; negative means the candidate improves the incumbent RETRAINPOOL pool. This is the right decorrelation-style search.
- Incumbent pool mean is ~4.65431 (RETRAINPOOL OOF 4.6542). First ledger records:
  * seed0 `5eb161c03586`: blend 4.65783, reward **+0.00352**, corr 0.994 -> worse than pool.
  * seed1/seed2 `aabd/e2f`: blend 4.65517, reward **+0.00086**, corr 0.987 -> still worse than pool.
- No candidate has a negative reward yet; no elites/holdout/ticket. The search may still find a complementary model, but current evidence is negative.
- Decision: monitor only; freeze unless the engine produces negative reward and then a proper holdout/deployment audit. No submission.
## 74. 2026-10-03 16:20 Dream-RSI v4 finished: best complementary reward -0.0164, no ticket or holdout

- The v4 engine (PID 27356) ran from 15:40 to about 16:16 (time cap) and is no longer running. It wrote `Z:\research\dream_rsi_v4\ledger.jsonl` and `elites.json`, but no deployment ticket or holdout.
- Objective: reward = best_blend(candidate, RETRAINPOOL) - pool_mean; negative = pool improvement. Pool mean 4.65431.
- Best elites:
  * t25 `94d72ac3b0cc`: reward **-0.01642**, solo 4.6814, blend **4.6379**, corr 0.9837 (w16 d2 lr1e-3 wd0.03 if0.20)
  * t13 `47010505b751`: reward -0.00843, blend 4.6459, corr 0.9896
  * t3 `35b11d0acc87`: reward -0.00792, blend 4.6464, corr 0.9836
  * All top candidates still have residual corr >=0.98 with the pool.
- The improvement is selected over ~33 engine iterations on the same folds; there is **no independent holdout and no deployment ticket** for t25. The engine's own 15:59 conclusion still stands: this recipe space cannot produce a strong decorrelated partner (max gain ~0.008 in the first 10 trials; even the later t25 outlier is only 0.016 and unvalidated). Local data is exhausted as a selection arbiter.
- Decision: **freeze; no ticket, no submission.** Optional follow-up only if authorised: holdout-audit t25 as a complement to RETRAINPOOL on the 689 rows and compare against T2/E235, then decide.
## 75. 2026-10-03 16:50 RETRAINPOOL_COMPL ticket audit: hard-reject on deployment rms

- An external `build_compl.py` built `求放过_RETRAINPOOL_COMPL_bf_tap_predict_round2.zip` at 16:18 using the best Dream-RSI v4 complementary genome (t25 `94d72ac3b0cc`) blended with the RETRAINPOOL pool. QA is clean: 322 rows, ids in order, iron byte-identical to E235/T2, only `result.csv`.
- Deployment level vs E235: meanD 0, mean|D| **0.5216**, **rms 0.6851**, max 2.386. Vs T2: meanD -0.1260, rms 0.7858.
- The underlying v4 t25 local blend was 4.6379 vs pool 4.6543 (reward -0.0164), solo 4.6814, corr 0.9837 — but that genome was selected over ~33 engine iterations, has no independent holdout, and still has residual correlation 0.984 with the pool.
- Hard-rule check: rms vs E235 **0.685 > 0.55**, so COMPL is a rejected deployed redistributor. It should not be submitted; it is more aggressive than W25/base.
- Probe ranking remains: **W75** (rms 0.166) > SPOUT (0.467) > HALF (0.332) > W25 (0.497) > COMPL (0.685, hard reject) ≈ POOL (0.663, hard reject). Never leave any probe as the last submission; protect E235.
## 76. 2026-10-03 17:20 Dream-RSI v5 structural axis running; no result yet

- External `dream_v5_struct.py` started at 17:16 (PID 36012). It tests the v3 best, v4 best and base genomes under three modes: `solo`, `spout` (spout-specialist routing) and `both` (multi-task iron+time), all judged by **complementarity** to the RETRAINPOOL pool (blend reward). Output will be `Z:\research\dream_rsi_v5\struct_axis.json`.
- No result file exists yet; no ticket or holdout.
- Separately, `predict_scores.py` formalizes expected official score bands for the existing probes under transfer ratios 0/0.2/0.5/1.0; it correctly notes the 1.0 column is a ceiling, not an expectation, and that |local dMAE|>=0.025 history is 0/4.
- Decision: monitor only; no candidate, no ticket, no submission. If v5 produces a negative reward (pool improvement), it needs holdout/level/ticket audit before any claim.
## 77. 2026-10-03 17:50 Dream-RSI v5 structural axis closed: spout/multi-task do NOT help

- `dream_v5_struct.py` finished and wrote `Z:\research\dream_rsi_v5\struct_axis.json`; it is no longer running.
- Results (gain = blend_with_pool - pool_mean; negative = improves pool; all use best w=0.25):
  * `v4best_solo`: solo 4.6814, corr 0.9835, **gain -0.0140** (the only pool improvement; already known from v4, no holdout).
  * `v3best_solo`: gain +0.0033; `v3best_spout`: +0.0192; `v3best_both`: +0.0080.
  * `v4best_spout`: +0.0028; `v4best_both`: +0.0200.
  * `base_solo`: +0.0101; `base_spout`: +0.0109; `base_both`: +0.0107.
- Spout-specialist and multi-task training lower correlation (down to 0.946 for base_spout) but their pool blends are **worse**, not better; the structural axis fails the complementarity test.
- Decision: freeze v5; no candidate, no ticket, no submission. The only negative-gain model remains the previously audited v4 t25 solo genome, for which the COMPL ticket is a hard-reject on deployment rms (0.685 > 0.55).
## 78. 2026-10-03 18:50 verify_compl direct check: COMPL local gain ~-0.013, but rms hard-reject remains

- `verify_compl.py` retrained the v4 t25 candidate directly on the 3 fold splits and blended it with the exact filtered pool (386 OOF arrays; pool mean 4.6543). No chaining.
- Per-fold results vs filtered pool:
  * dev0: cand 4.8569, pool 4.8726; w0.25 4.8442, w0.50 4.8350 (better)
  * dev1: cand 4.4864, pool 4.4780; w0.25 4.4631, w0.50 4.4630 (better)
  * dev2: cand 4.7007, pool 4.6124; w0.25 4.6157, w0.50 4.6391 (worse)
- Mean w0.25 ~4.6410 (-0.0133 vs pool), w0.50 ~4.6457 (-0.0086); consistent with the v4 t25 reward (-0.0140).
- The COMPL ticket's deployment rms vs E235 remains **0.685 > 0.55 hard veto**; no independent holdout. It remains an aggressive hard-reject, not a submission candidate. W75 (rms 0.166) remains best risk-adjusted.
## 79. 2026-10-03 19:20 External audit corrects Dream/v4/v5/v6 and ticket-integrity claims

The updated `RETRAINPOOL_20261003.md` contains a self-audit that overturns several earlier interpretations:

- **Dream surrogate/critic never worked.** In v3.1/v4, `preds` has shape (3,N) but `util()` evaluates `preds @ v` with `v` length 61; this raises unless N==61, and the exception is swallowed, returning 0.0 for every candidate. `argmax` then always picks the first proposal. The advertised UCB/critic ranking did **not** function; the engine was effectively random + elite-biased mutation.
- **v4 crossover also broken:** `v=a.get(k,b.get(k))` always takes parent A and ignores the RNG, so crossover is a copy of A. (v3.1's crossover was correct; the v4 simplification introduced the bug.)
- **The 689-row holdout is not fully independent.** Search-time fold models were trained with `mask = all rows except the fold's valid`, which *includes* the 689 holdout rows. Only the final scoring model excluded them. So "never trained on" is false. The bagged -0.024 s vs control remains a useful internal check, but it is not a clean external holdout.
- **SPOUT ticket basis mismatch:** local routing used 386 pool members, while the submitted ticket uses 125 full-prediction members; per-row differences reach ~0.516 s. Also the local parent reconstructs T2 while the submitted ticket is anchored to E235, so the spout gain is not proven relative to E235.
- **COMPL reproducibility insufficient:** the build script did not save model state/selected epochs; no two-process independent reproduction was done. Its causal local gain (~-0.013 at w0.25) is direct but not determinism-verified.
- **Score extrapolation unit warning:** local-to-official transfer is not reliably calibrated (E235 local +0.002209 written as ~0.002 s is a unit-scale trap); predicted success probabilities are not a submission basis.

What still stands:
- Official receipt facts (E235 96.5136 / T2 96.5116 / W07b 96.5130 / unc 96.4922).
- rms-vs-official risk relationship; large-shape changes 0/4.
- Iron closed (learning curve), strong decorrelation partner absent, v5 structural axis negative, v6 target smoothing negative.
- Local selection data exhausted; only the leaderboard can discriminate.

Decision: freeze; no Dream-derived ticket is submission-grade. If the platform takes the highest score, W75 remains the only probe with direct QA and rms 0.166; SPOUT is caveated; COMPL is a hard-reject (rms 0.685). E235 remains the floor and, under the last-counts rule, the last submission. No auto-submission.
## 80. 2026-10-03 19:50 SPOUTv2, COMPL reproducibility, Dream-RSI v7 update

### 80.1 SPOUTv2 (member-basis correction)
- New ticket `求放过_RETRAINPOOL_SPOUTv2_bf_tap_predict_round2.zip` (zip `abb85982cadbbc71...`, inner `abda333fe8fa8209...`), built 19:26.
- QA clean: 322 rows, ids in order, iron byte-identical, only `result.csv`.
- Local basis now uses the same 141-member pool that has both OOF and full predictions: pool141 4.6602, T2loc 4.6978, **routed 4.6419 (-0.0559)**, per fold dev0 4.8546 (<4.8628), dev1 4.4871 (<4.5452), dev2 4.5837 (<4.6852) — **3/3 folds positive**.
- Deployment level vs E235: meanD 0, mean|D| 0.2814, **rms 0.4403**, max 1.684. Below the 0.55 hard veto, but much larger than W75's 0.166.
- Status: aggressive probe; the member-set mismatch is resolved. Still never last.

### 80.2 COMPL reproducibility
- Two independent full refits (refitB1/refitB2, same recipe/seed) are **bit-identical (max|d|=0)**. The ticket candidate matches the refit shape; only a constant 0.1052 s level offset remains (explained by mean-alignment).
- So the COMPL determinism concern is addressed for same-recipe/cross-process refits; model-weight serialization still not provided. The deployment rms vs E235 remains **0.685 > 0.55 hard veto**, so COMPL stays a hard-reject.

### 80.3 Dream-RSI v7
- v7 corrects the surrogate and crossover bugs and enforces strict search isolation (search trains only on 2065 dev rows; the 689 holdout rows are never touched). Self-test passed (critic spread 0.0141; crossover differs from parent A in 5/22 fields).
- It ran 10 iterations: best reward +0.0315 (worse than parent 4.7414), all candidates worse; crashed at t11 with `ValueError: Named pairs require additive backbone and explicit input_features`. No holdout, no ticket.
- Decision: v7 closed/failed; no candidate.

### 80.4 Decision
- Freeze all Dream branches; no submission.
- Probe ranking: **W75** (best risk-adjusted, rms 0.166) > **SPOUTv2** (aggressive but corrected basis, local -0.0559, rms 0.440) > HALF (0.332), W25 (0.497); COMPL/POOL hard-reject.
- E235 remains official best and the floor; protect it as last under the last-counts rule. No auto-submission.
## 81. 2026-10-03 20:20 Dream-RSI v7 corrected run: clean isolated holdout lead, but no ticket and no champion comparison

- After the earlier crash, v7 was fixed and reran cleanly (19:53-20:09). It now enforces strict isolation: search trains only on the 2065 DEV rows; the 689-row holdout is never touched. Self-tests confirm the critic is informative and crossover mixes fields.
- Dev-fold search results: all 14 clean records were **worse than parent** (best reward +0.0315 vs parent PREF 4.7414). The engine did not beat the parent on the selection folds.
- Clean isolated holdout (689 rows, never trained on):
  * control seed0 4.8559, control seed1 4.7698
  * v7_best0 4.6368, **v7_best1 4.6219**, v7_best2 4.6408
  * bagged 8 seeds: engine 4.5938 vs control 4.6048 -> **-0.0110 s**
- Caveats: the controls are only seed0/seed1, excluding the known seed2/Optuna genome; there is no comparison against T2/E235, c8/trust64 or the RETRAINPOOL pool on the same holdout. The holdout delta is small (-0.011) and seed-spread is large (engine seeds 4.58-4.67, control 4.58-4.77). No full 322-row ticket, no deployment rms/level QA, no determinism/refit audit.
- Decision: treat v7 as a **weak clean-holdout lead only**; freeze. It must be compared head-to-head with T2/E235 and RETRAINPOOL on the same rows and then pass the standard level/rms/determinism ticket audit before any claim. No ticket, no submission.
## 82. 2026-10-03 21:15 Provenance check for the 141-member RETRAINPOOL pool: 6/6 bitwise reproductions

- New provenance work (`PROVENANCE_141.md/json`, `PROVENANCE_SAMPLE_CHECK.json`) covers the 141-member pool used by RETRAINPOOL/SPOUTv2: cfgpool 117 + xpool 24.
- Status is explicitly `RECONSTRUCTED BY FAMILY, NOT RECORDED AT GENERATION TIME`. Input hashes, generator-script hashes and current dependency versions are recorded; a 6-member sample (c8/c10/o1/x1/x2/x3) was regenerated and is **bitwise identical (max|d|=0)**.
- Remaining gaps: generation-time script/git commit not recorded; full-refit selected epochs not saved; global torch/numpy RNG state not recorded; per-member deviations from family defaults are reconstructable only from the scripts.
- Net effect: member provenance/reproducibility for W75/SPOUTv2/COMPL is strengthened. No new candidate, ticket, or receipt; official best remains E235 96.5136. No auto-submission.
## 83. 2026-10-03 21:30 HANDOVER_20261003 confirms highest-score rule; final deliverable state

- `Z:\HANDOVER_20261003.md` (21:16) states the platform takes the **highest score** (user-confirmed). This resolves the earlier last-submission ambiguity: E235 96.5136 is a permanent floor, and the QA'd probes are optional free information shots.
- Deliverable probes (all QA: 322 rows, ID order, iron byte-identical, only result.csv):
  1. `RETRAINPOOL_W75` - local -0.0253, rms 0.166; expectation +0.001..+0.002 (win probability ~40%).
  2. `RETRAINPOOL_SPOUTv2` - local -0.0559 (3/3 folds), rms 0.467; expectation 0.000 +/-0.005.
  3. `RETRAINPOOL_COMPL` - local -0.0568, rms 0.685; expectation 0.000 +/-0.005 (hard-reject under the 0.55 rms rule).
  - Old SPOUT is discarded (member-set mismatch); HALF/W25/POOL are secondary.
  - No ticket is proven to reach 96.52; that would require transfer ratio >=0.29 while large-shape changes are 0/4 officially.
- Closed directions: iron, decorrelation, spout/multi-task, target smoothing, Dream engines (best strict-holdout gain -0.011, search method unvalidated).
- Audit fixes: critic dimension bug fixed in v7 (plus a deeper mlp pair_names type bug invalidating v3/v4 mlp space); crossover fixed; 689-row isolation fixed in v7; SPOUTv2 member basis fixed; COMPL two-refit reproducibility fixed (frozen-weight inference still missing); 141-member provenance sample 6/6 bitwise.
- Decision: freeze research. If the user chooses to spend submission slots, W75 first, SPOUTv2 second; COMPL only with explicit acceptance of its rms risk. E235 remains the floor. No auto-submission.
## 84. 2026-10-03 22:50 Full 141-member provenance regeneration in progress

- `prov_full.py` is regenerating all 141 cached members (cfgpool 117 + xpool 24) from the recorded generator scripts, configs, seeds and current inputs, comparing bitwise.
- At 22:46 it had checked 77/141 members; **all bitwise True with max|d|=0.00e+00**; no failures/exceptions so far. The remaining members are still processing.
- This completes the reproducibility verification for the W75/SPOUTv2/COMPL member base. No new candidate, ticket, receipt, or official score; E235 96.5136 remains the floor. No auto-submission.
## 85. 2026-10-03 23:40 Full provenance check complete: 141/141 members bitwise identical

- `PROV_FULL.json` written at 23:38: **141/141 members reproduced bitwise**, zero failures, max|d|=0.
- Generator hashes recorded: train_cfg.py `733d2e28...`, train_x.py `c628f394...`, distribution_x.py `a8274986...`, recipe.json `88b88539...`.
- This closes the member-base provenance gap for RETRAINPOOL/W75/SPOUTv2/COMPL. Remaining non-reproducibility gaps are limited to full-refit selected epochs/RNG and frozen-weight inference, already noted.
- No new candidate, ticket, receipt or official score. E235 96.5136 remains the floor; probes W75 (best risk-adjusted), SPOUTv2 (aggressive); no auto-submission.
## 86. 2026-10-04 00:20 day2_trackA attempt crashed immediately; no result

- `day2_trackA.py` (derived ratio/rank/product features + joint iron+time training, strict 2065/689 isolation) crashed on its first fit: `ValueError: Selected feature missing from supplied names` because it passed `feature_names=None` to `fit_predict`. No `trackA.json`, no candidate, no ticket.
- `show_paths.py` confirms the recommended artifacts and hashes: W75 (`D:\AI+钢铁1\求放过_RETRAINPOOL_W75_...zip`), SPOUTv2 (`...SPOUTv2_...zip`), E235 (`D:\AI+钢铁2\...\user_requested_E235\package\...zip`).
- Decision: track A failed at launch; freeze. No candidate, no submission; E235 floor unchanged.
## 87. 2026-10-04 00:50 CROSSPOOL ticket audit: union dilutes; hard-reject; day2 iron/row negative

### 87.1 CROSSPOOL
- `CROSSPOOL` was built from my 423 matched OOF/full experts plus 11 codex cloud families (6 deployment columns); QA is clean (322 rows, ids in order, iron byte-identical, only result.csv).
- Local direct measurement: my pool 4.6601; codex solo families 4.6709-4.6835; **UNION equal-weight 4.6637 (+0.0036 vs my pool)**.
- Out-of-selection test (weight chosen on dev0 = 0.2): union **4.5711 vs my pool 4.5487 -> +0.0224 worse**.
- Deployment level vs E235: meanD 0, mean|D| 0.2832, rms 0.3451. Low rms, but the candidate is worse than the incumbent pool; **hard-reject**.
- Audit note: re-running `crosspool.py` to capture metrics rewrote the zip wrapper. Inner CSV is unchanged (`5308a29b...`); zip hash changed from `e474b8fd...` to `80214329...`. Predictions identical; use the CSV hash if needed. No submission.

### 87.2 Day-2 iron
- All fresh iron models are far worse than the champion: best `cat_quant50+feat0` 23.143 vs champion 20.057 (+3.086), worst +5.820. Iron remains closed.

### 87.3 Day-2 row structure
- Train nearest-neighbor distances: min 1.3255, median 2.5277; no duplicate/equal feature rows; test rows have no exact train matches; row-index correlations ~0. So no row-matching/escalation signal. Closed.

### 87.4 Decision
- POSTMORTEM's union-pool suggestion is not supported by direct measurement; cross-workspace union dilutes (codex families are weaker and highly correlated).
- E235 remains the floor; W75 remains best risk-adjusted; SPOUTv2 aggressive; CROSSPOOL hard-reject. No auto-submission.
## 88. 2026-10-04 01:20 TabPFN capacity route: checkpoint downloaded, CPU results worse than parent

- TabPFN v2.5 checkpoints (`default`, `real`, ~40.8 MB each) were downloaded to `Z:\models\`.
- `tabpfn_real.py` evaluated the `real` checkpoint on CPU: dev0 median MAE **5.1640** vs T2loc parent 4.7055 (**+0.458 worse**), ~260 s.
- `tabpfn_eval.py` results: time median dev0 **5.1124** (worse), dev1 **4.6996** (roughly parent parity), ~300-326 s per fold; no complete dev2/3-fold result.
- No ticket, no candidate. The pretrained capacity route is currently **worse and far too slow on CPU**; freeze unless GPU resources are provided and a full 3-fold + candidate/level audit is run. E235 remains the floor; no auto-submission.
## 89. 2026-10-04 01:50 TabPFN/TabICL/TabDPT capacity route: weak and hard-reject; variants pending

- **TabPFN v2.5** was evaluated on CPU:
  * dev1: TabPFN 4.6996 vs pool 4.4788, corr 0.9409, best same-fold blend w=0.85 -> 4.4692 (local -0.0096).
  * dev2: TabPFN 4.8499 vs pool 4.6185, corr 0.9494, best same-fold blend w=0.90 -> 4.6159 (local -0.0026).
  * No crossfold/independent holdout result was saved; CPU cost ~260-330 s per fold.
- **TABPFN_BLEND ticket** (0.90*RETRAINPOOL + 0.10 full-fit TabPFN): QA cleans, but deployment rms vs E235 = **0.6104 > 0.55 hard veto**; local gain is small and weight-selected on the same folds. **Hard-reject.**
- **TabICL / TabDPT**: too weak to bind; TabDPT dev1 MAE 6.062 / dev2 6.106 vs pool 4.479 / 4.618, corr 0.739 / 0.787, best blend w=1.00 (zero weight), gain 0.000. Closed.
- A TabPFN variants run (quantiles/low-skew checkpoints) started at 01:46; `variants.log` is still empty (no result yet). Monitor only; without GPU this route is slow and currently non-competitive.
- Decision: freeze the capacity-model route; TABPFN_BLEND hard-reject; no ticket/submission. E235 floor; W75 remains best risk-adjusted probe.
## 90. 2026-10-04 02:20 Foundation-model standalone tickets + TabPFN variants: hard-reject

- Standalone tickets (foundation model's own time column + champion iron) were built for TabPFN default, TabPFN low-skew and TabICL. QA is clean (322 rows/ids/iron), but deployment deviations vs E235 are enormous:
  * TABPFN_ONLY rms **1.6329**, max 6.84
  * TABPFN_LOWSKEW_ONLY rms **1.6313**, max 6.75
  * TABICL_ONLY rms **3.7348**, max 17.33
  All are far above the 0.55 hard veto -> hard-reject.
- TabPFN variants on the fold protocol: lowskew dev1 gain -0.0094, quantiles dev1 -0.0109; both dev2 chose w=1.00 (zero gain). No crossfold/independent holdout saved. Same weak, same-fold pattern as the default checkpoint; not a submission candidate.
- Decision: capacity/foundation-model route frozen; all standalone and blend tickets hard-reject. E235 floor; W75 remains best risk-adjusted; no auto-submission.
## 91. 2026-10-04 02:50 MORNING_VERIFY_20261004: critical E235 path trap; S5 = 0 valid passes

- `MORNING_VERIFY_20261004.md` independently recomputed every candidate from raw zips. All documented rms values were confirmed:
  W75 0.1657, HALF 0.3315, SPOUTv2 0.4403, old SPOUT 0.4671, W25 0.4972, POOL 0.6629 (>0.55), COMPL 0.6851 (>0.55), CROSSPOOL 0.3451 (OOS-reject), TABPFN_BLEND 0.6104 (hard reject), TABPFN/TABICL standalone 1.6329/3.7348 (hard reject). Top-5 zip hashes match the documented prefixes.
- **CRITICAL PATH TRAP:** `Z:\求放过_bf_tap_predict_round2.zip` - referenced as the "E235 floor" in `SUBMIT_LIST_20261003.md` - is actually **byte-identical to T2** (score 96.5116, sha bf135063...), not E235. Do not submit that path.
- True E235: `Z:\SUBMIT_5\99_E235_floor.zip` sha256 `010e0e6acd4cf612...`; a byte-identical verified copy was created at `Z:\VERIFIED_E235_floor_010e0e6a.zip`.
- E235 vs T2 measured: time Δmean -0.126, shape rms 0.407, iron identical; official 96.5136 > 96.5116.
- Gate status: S1/S2 (iron) no; S3 (proxy) no; S4 (time bar) no - W75 local -0.0253 is not <= -0.05. **S5: 0 valid passes.**
- Variants2: TabPFN small checkpoint dev1 -0.0017, dev2 -0.0001 (negligible); TabDPT_ONLY deployment rms vs E235 **4.3642** (hard reject). Capacity route closed.
- Decision: freeze; keep true E235 as floor/last; no submission. If slots are used to calibrate transfer, W75 remains the best risk-adjusted probe, but verify hash 010e0e6a... and never use the T2-named path.
## 92. 2026-10-04 03:20 TabPFN variants2 closed; XGBoost diversity probe started

- TabPFN variants2 results (small / variant / realvar checkpoints, fold protocol):
  * small: dev1 gain -0.0017, dev2 -0.0001
  * variant: dev1 -0.0019, dev2 -0.0002
  * realvar: dev1 -0.0017, dev2 -0.0000
  All are negligible; capacity/foundation-model route is closed. No ticket.
- `xgb_eval.py` started at 03:16: three XGBoost variants (MAE, deep MAE, pseudo-Huber) as potential diverse partners; writes `Z:\research\tabpfn\xgb.json`. No output yet; monitor only.
- No new receipt; critical E235 path trap and S5=0 valid passes remain in force. Freeze; no auto-submission.
## 93. 2026-10-04 03:50 XGBoost diversity closed; TabPFN16/W75 blend still running

- XGBoost diversity probe (`xgb.json`):
  * xgb_mae: MAE 7.008/7.074/7.424 vs pool 4.883/4.479/4.619, corr 0.681/0.677/0.703; best w=0.02 gains dev0 -0.0025, dev1 +0.0054, dev2 +0.0093.
  * xgb_mae_d: MAE 7.600/7.744/8.362, corr 0.614/0.637/0.633; gains -0.0033/+0.0082/+0.0095.
  * xgb_pseudo: predictions exploded (~1.6e6 MAE), useless.
  Sign flips across folds (dev0 negative, dev1/dev2 positive at tiny w=0.02); no robust diverse partner. Closed.
- `tabpfn16_and_w75.py` is still running (PID 14636; 16-estimator TabPFN is very slow). dev1 recorded gain -0.0081 at 1023 s. It intends to build `W75_TABPFN` = 0.75*E235 + 0.22*pool + 0.03*TabPFN, but the ticket is not yet built (dev2 still running). Monitor only; no candidate/ticket yet.
- No new receipt; critical E235 path trap (use `VERIFIED_E235_floor_010e0e6a.zip`, sha 010e0e6a...) and S5=0 valid passes remain in force. Freeze; no auto-submission.
## 94. 2026-10-04 04:20 W75_TABPFN ticket: QA clean, local roughly equal to W75; XGBoost closed

- `W75_TABPFN` ticket was built at 03:52 (0.75*E235 + 0.22*pool + 0.03*TabPFN16). QA clean: 322 rows, ids in order, iron byte-identical, only result.csv; zip `6c6cd218fb37ef47...`, inner `b19f3ab442742ec5...`.
- Deployment level vs E235: meanD 0, mean|D| 0.1190, **rms 0.1514**, max 0.531 (slightly lower than W75's 0.166).
- Direct local fold audit vs T2loc:
  * dev1: W75 proxy gain -0.0256; W75_TABPFN gain -0.0268 (slightly better)
  * dev2: W75 proxy gain -0.0347; W75_TABPFN gain -0.0304 (slightly worse)
  Net: roughly equal to W75, no clear improvement; a secondary probe, not a new best.
- XGBoost diversity probe closed (sign-flipping tiny-w gains; pseudo-Huber exploded). TabPFN variants2 closed negligible.
- New scripts (`tabpfn_eng.py`, `spout_weight.py`, `multi_variant.py`) are running/pending; no result yet. Monitor only.
- Critical E235 path trap and S5=0 valid passes remain in force. Freeze; no auto-submission.
## 95. 2026-10-04 09:20 SUBMIT_GUIDE audit: 9 SUBMIT_FINAL tickets verified; W12/COMPL rms conflict

- `D:\AI+钢铁1\SUBMIT_FINAL\` now contains the submission set: `01_TABPFN_BLEND_W12.zip`, `02_W75_TABPFN.zip`, `03_SPOUTv2.zip`, `04_COMPL.zip`, `05_W75.zip`, `90_TABPFN_ONLY.zip`, `91_TABICL_ONLY.zip`, `92_TABDPT_ONLY.zip`, `99_E235_floor.zip`.
- All 9 tickets QA clean (322 rows, ids in order, iron byte-identical, only result.csv); hashes match `SUBMIT_GUIDE.md`. `99_E235_floor.zip` is the true E235 (010e0e6a...), so the earlier T2-path trap is avoided in the submission folder.
- Guide order by documented evidence:
  1. `TABPFN_BLEND_W12` - two folds both positive (-0.0085/-0.0025 at w=0.02..0.20), corr ~0.94 new error source; **but deployment rms vs E235 = 0.6058 > 0.55 hard veto**.
  2. `W75_TABPFN` - rms 0.1514, local roughly equal W75.
  3. `SPOUTv2` - 3/3 folds local -0.0559; rms 0.4403.
  4. `COMPL` - local -0.0568; **rms 0.6851 > 0.55 hard veto**.
  5. `W75` - local -0.0253; rms 0.1657.
  90/91/92 are external model-only verification tickets; 99 is the floor.
- Conflict: our rms-vs-official rule hard-rejects W12 and COMPL, while the guide ranks them #1/#4 on local evidence. W75_TABPFN/W75/SPOUTv2 are inside/near the historical envelope. If the user wants to test the new-error-source hypothesis, W12 is a deliberate high-variance experiment, not the risk-adjusted first choice. Recommended risk-adjusted order: W75 (or W75_TABPFN) first, SPOUTv2 second, W12 only with eyes open, COMPL not recommended.
- Platform scoring-rule caveat remains: highest-score => order is information-only and E235 floor is safe; last-counts => true E235 must be last. No auto-submission.
## 96. 2026-10-04 10:20 TRIMPOOL / TABPFN_TRIMPOOL_W12 tickets: hard-reject on rms

- Two new tickets were built at 10:14:
  * `TRIMPOOL` (trimmed pool mean): zip `0bffdf86fffeab6f...`, inner `3fe0093a619afa67...`; deployment rms vs E235 **0.6505 > 0.55 hard veto**.
  * `TABPFN_TRIMPOOL_W12` (trimmed pool + 12% TabPFN): zip `19009ca156d724af...`, inner `e4159cef3b9072b4...`; rms vs E235 **0.5991 > 0.55 hard veto**.
- QA is otherwise clean (322 rows/ids/iron), but both exceed the hard rms rule; the trimmed-pool variants do not fix the W12 shape risk.
- Risk-adjusted probe set remains W75 (rms 0.166), W75_TABPFN (0.151), SPOUTv2 (0.440); original W12 (0.606) and COMPL (0.685) are deliberate aggressive experiments only. E235 floor; no auto-submission.
## 97. 2026-10-04 10:50 TabPFN small-context experiment started; TRIMPOOL variants remain hard-reject

- `tabpfn_ctx.py` started at 10:45: tests TabPFN in its designed regime with small context (256/512/1024 rows), dev1/dev2. `ctx.log` is still empty (warning only: CPU with >200 samples is slow). No result yet; monitor.
- TRIMPOOL and TABPFN_TRIMPOOL_W12 remain hard-rejected on deployment rms (0.6505 / 0.5991 > 0.55); no fix to the W12 shape risk.
- Risk-adjusted probe set unchanged: W75 (rms 0.166), W75_TABPFN (0.151), SPOUTv2 (0.440). E235 floor; no auto-submission.
## 98. 2026-10-04 11:20 TabPFN context experiments confirm capacity route is weak

- `tabpfn_ctxfull.py` reproduced the original full non-leaking context results: dev0 5.1124, dev1 4.6996, dev2 4.8499 (all worse than or near-parity with the pool; no change).
- `tabpfn_ctx.py` small-context regime: 256 rows dev1 6.3287, 512 rows dev1 5.2176; still far worse than the pool 4.4788. No competitive result.
- Capacity/foundation-model route remains closed; no ticket. E235 floor; W75/W75_TABPFN/SPOUTv2 remain the risk-adjusted probes; no auto-submission.
## 99. 2026-10-04 11:50 TabPFN3.5 also weak; capacity route fully closed

- TabPFN3.5 fold results: dev1 MAE 4.8598, dev2 5.0923 vs pool 4.4788/4.6185; corr 0.9098/0.9076; best same-fold blend w=0.08 gives gains -0.0028/-0.0050.
- This is weaker and more correlated than v2.5; no ticket. Combined with the context experiments, the foundation/capacity route is fully closed.
- Risk-adjusted probes remain W75 (rms 0.166), W75_TABPFN (0.151), SPOUTv2 (0.440); E235 floor; no auto-submission.
## 100. 2026-10-04 12:20 TABPFN_DUO_TRIMPOOL: hard-reject on rms

- New ticket `TABPFN_DUO_TRIMPOOL` built at 11:56: trim0.15 pool + 10% TabPFN2.5 + 4% TabPFN3.5; zip `41066d1048f3fc62...`, inner `78216954e0d1b463...`.
- QA clean (322 rows/ids/iron), but deployment rms vs E235 = **0.5875 > 0.55 hard veto** (vs E235 meanD 0, mean|D| 0.4641, max 1.746).
- Adding a second foundation model does not fix the shape-risk; capacity route remains closed. No ticket/submission.
- Risk-adjusted probes unchanged: W75 (0.166), W75_TABPFN (0.151), SPOUTv2 (0.440); E235 floor; no auto-submission.
## 101. 2026-10-04 14:50 TabPFN quantiles variant: no consistent gain; capacity route closed

- TabPFN v2.5 quantiles checkpoint: dev1 MAE 4.6726 vs pool 4.4788 (corr 0.9417, best w=0.16 gain -0.0110); dev2 MAE 4.8683 vs pool 4.6185 (corr 0.9537, best w=0.02 gain +0.0003).
- No consistent two-fold gain; dev2 is effectively zero. No ticket; capacity/foundation-model route remains closed.
- Risk-adjusted probes unchanged: W75 (0.166), W75_TABPFN (0.151), SPOUTv2 (0.440); E235 floor; no auto-submission.
## 102. 2026-10-04 15:50 New iron attack2 / local score tools running; no result yet

- `iron_attack2.py` (PID 21700) is re-testing iron with CatBoost (3 seeds) + TabPFN on dev0/1/2, compared to the champion iron proxy (20.316/20.086/19.769). It has written prediction arrays but no result log yet. Prior extensive iron evidence (learning curve, blends, level shifts) says fresh models are ~13-20% worse; no reason yet to expect a change.
- `local_official_score.py` computes the official-formula local score on the 2065 dev rows (same formula, different row set) and compares T2loc/POOL/TRIMPOOL/W75/HALF/W25 and TabPFN blends. This is a calibration tool, not a submission candidate.
- No new tickets/receipts; E235 floor and probe set unchanged. No auto-submission.
## 103. 2026-10-04 16:20 Iron attack2 completed: all fresh/blended iron models much worse

- `iron_results.json`: champion proxy mean 20.057 s.
  * dev0: champ 20.316 | CB3 23.228 | TabPFN 21.413 | blend 21.673
  * dev1: champ 20.086 | CB3 23.202 | TabPFN 20.400 | blend 21.122
  * dev2: champ 19.769 | CB3 22.332 | TabPFN 20.592 | blend 20.882
- TabPFN is the best fresh partner but still +0.31..+1.10 worse per fold; CatBoost +2.6..+3.1; all blends worse. Iron remains definitively closed. No ticket.
- Risk-adjusted probes unchanged: W75 (0.166), W75_TABPFN (0.151), SPOUTv2 (0.440); E235 floor; no auto-submission.
## 104. 2026-10-04 16:50 Iron3 variants all worse; iron fully closed

- Iron3 tested four foundation-model variants on dev1: lowskew 20.1996, small 20.3975, quant 20.3608, v35 21.2105 vs champion proxy 20.086. All worse.
- Combined with iron_attack2 (CatBoost/TabPFN all worse) and the learning-curve evidence, iron is definitively closed. No ticket.
- Risk-adjusted probes unchanged: W75 (0.166), W75_TABPFN (0.151), SPOUTv2 (0.440); E235 floor; no auto-submission.
## 105. 2026-10-04 17:20 Iron lowskew blend sign-flips; iron fully closed

- Iron lowskew full-fold results: dev0 21.3802, dev1 20.1996, dev2 20.5188 vs champion 20.316/20.086/19.769 (all worse).
- Champion+lowskew blends show sign flip: dev0 worsens (+0.009 at w=0.05 to +0.339 at w=0.50), dev1 improves (-0.046 to -0.232), dev2 is ~flat/slightly worse. No weight is robust across folds.
- Iron is definitively closed. No ticket. Risk-adjusted time probes unchanged: W75 (0.166), W75_TABPFN (0.151), SPOUTv2 (0.440); E235 floor; no auto-submission.
## 106. 2026-10-04 17:50 Iron4 variants also worse; iron closed

- Iron4 (TabPFN variants, absolute MAE): log dev0/1/2 21.3851/20.1648/20.5092; small dev0/dev2 21.4547/20.6148; quant dev0/dev2 21.4474/20.7061 vs champion 20.316/20.086/19.769. All worse.
- A v3.5 variant run is still processing; prior v35 dev1 was 21.21 vs champion 20.086. No reason to expect a reversal.
- Iron remains definitively closed; no ticket. Risk-adjusted time probes unchanged (W75/W75_TABPFN/SPOUTv2); E235 floor; no auto-submission.
## 107. 2026-10-04 18:20 Iron4 v35 and iron5 spout-iron worse; iron closed

- Iron4 v35: dev0 22.4233, dev2 21.2234 vs champion 20.316/19.769 (dev1 previously 21.2105 vs 20.086). All worse.
- Iron5 spout-specialist iron: dev0 21.8287, dev1 21.2193, dev2 21.1481 vs champion 20.316/20.086/19.769. All worse. B/C logs are empty (pending/failed).
- Iron remains definitively closed. No ticket. Risk-adjusted time probes unchanged (W75/W75_TABPFN/SPOUTv2); E235 floor; no auto-submission.
## 108. 2026-10-04 18:50 Iron5 results negative/mixed; iron6 BOTH_NEW ticket pending (high-risk, unvalidated iron)

- Iron5:
  * B xpool-time-iron: dev0 20.6538, dev1 19.8901, dev2 19.8822 vs champion 20.316/20.086/19.769 -> worse on dev0/dev2, better only on dev1 (mixed sign; no robust gain).
  * C log seeds: dev0 21.25/21.34, dev1 20.17/20.24, dev2 20.48/20.47 -> all far worse.
- Iron6 `iron_new_ticket.py` is building a new full-fit low-skew TabPFN iron column (with CatBoost time as feature), then a `BOTH_NEW` ticket = new iron + DUO_TRIMPOOL time column. `BOTH_NEW` is **not built yet**. The new iron has no OOF/validated evidence; every iron variant tested so far is worse cross-fold, and the DUO time column is already hard-reject (rms 0.5875). Treat BOTH_NEW as high-risk/not recommended if it appears.
- No submission; E235 floor; risk-adjusted time probes unchanged (W75/W75_TABPFN/SPOUTv2).
## 109. 2026-10-04 19:20 BOTH_NEW ticket built but is doubly high-risk; iron7 mixed; iron closed

- `BOTH_NEW` (new full-fit low-skew TabPFN iron + DUO_TRIMPOOL time): zip `1be50b5843d1d771...`, inner `ef163ae0fe2b62b2...`.
- QA: 322 rows/ids, but the **iron column differs hugely from E235**: meanD -0.2885, mean|D| 5.3690, rms 6.9011, max 22.114, min-max 329.6-803.7. The new iron has no OOF validation and all cross-fold iron variants are worse.
- Time column = DUO_TRIMPOOL, already hard-reject (rms 0.5875 > 0.55).
- Verdict: do not submit BOTH_NEW; it changes both columns in unvalidated/high-risk ways.
- Iron7 variants: log/small/quant dev0 ~20.64-20.65, dev1 ~19.89-20.03 vs champion 20.316/20.086; dev0 worse, dev1 slightly better, no robust gain. Iron remains closed.
- Risk-adjusted time probes unchanged: W75 (0.166), W75_TABPFN (0.151), SPOUTv2 (0.440); E235 floor; no auto-submission.
## 110. 2026-10-04 19:50 Iron8/iron9 variants all worse; iron remains closed

- Iron8 FAIR: dev0 21.5065, dev1 20.5932, dev2 20.5219 vs champion 20.316/20.086/19.769. All worse.
- Iron9 CLEAN (best-time-column feature): dev0 20.9204, dev1 20.2577, dev2 20.0341 vs champion. All worse.
- Combined with iron4/5/6/7, iron is definitively closed; no ticket. BOTH_NEW remains doubly high-risk (iron rms 6.90, time rms 0.5875) and is not recommended.
- Risk-adjusted time probes unchanged: W75 (0.166), W75_TABPFN (0.151), SPOUTv2 (0.440); E235 floor; no auto-submission.
## 111. 2026-10-04 20:20 Iron10 physics/residual attempts fail; iron closed

- Iron10 PHYS (physics features only): dev0 58.6989, dev1 56.8182, dev2 59.7303 vs champion 20.316/20.086/19.769 (catastrophic).
- Iron10 RESID: base 21.4009/20.2070/20.5521, correction selects w=0 -> no change (residual model adds nothing).
- Iron is definitively closed; BOTH_NEW remains not recommended. Risk-adjusted time probes unchanged (W75/W75_TABPFN/SPOUTv2); E235 floor; no auto-submission.
## 112. 2026-10-04 20:50 Reproduction tickets MODEL_BOTH / DUO_REPRO / POOL141_REPRO: still hard-reject

- New tickets at 20:23-20:32:
  * `MODEL_BOTH`: iron column differs from E235 (rms 5.5142), time rms 0.5875 -> doubly high-risk; do not submit.
  * `DUO_REPRO`: iron byte-identical, time rms 0.5880 > 0.55 -> hard-reject reproduction.
  * `POOL141_REPRO`: iron byte-identical, time rms 0.6291 > 0.55 -> hard-reject reproduction.
- `REPRO_RUN141` logs show the 141 experts being regenerated for end-to-end reproducibility; this strengthens provenance but does not change candidate status.
- Risk-adjusted time probes unchanged: W75 (0.166), W75_TABPFN (0.151), SPOUTv2 (0.440); E235 floor; no auto-submission.
## 113. 2026-10-04 21:20 Reproduction verification: TabPFN full predictions bitwise stable; repro_both crashed

- `REPRO_VERIFY_BOTH/run.log`: TabPFN2.5 rerun vs saved max|d|=0.000e+00; TabPFN3.5 max|d|=0.000e+00. Full-fit foundation predictions are reproducible.
- `repro_both.py` crashed with `FileNotFoundError` for `.../r19b/dev2/PROTOCOL.json` (dev2 protocol lives under the structural path), so its recipe re-verification did not complete. No candidate/ticket.
- Risk-adjusted probes unchanged: W75 (0.166), W75_TABPFN (0.151), SPOUTv2 (0.440); E235 floor; no auto-submission.
## 114. 2026-10-04 21:50 Rebuilt-141 tickets: W75_141_TABPFN rms 0.1468; BLEND141_W12 / DUO141 hard-reject

- `rebuild141` produced three tickets:
  * `W75_141_TABPFN`: iron byte-identical to E235, time rms **0.1468** (slightly better than W75_TABPFN 0.1514), max 0.488. A secondary small-shape probe, not a proven improvement.
  * `BLEND141_W12`: time rms 0.5873 > 0.55 hard-reject.
  * `DUO141`: time rms 0.5875 > 0.55 hard-reject.
- `poolT_folds` finished training 40 new experts (seeds 500033-500040 across 4 shards); `evalT.py`/`lineT.py`/`build_both141.py` may extend the pool. No evaluated result yet; monitor.
- Risk-adjusted probes: W75 (0.166), W75_141_TABPFN/W75_TABPFN (~0.147-0.151), SPOUTv2 (0.440). E235 floor; no auto-submission.
## 115. 2026-10-04 22:20 MODEL_BOTH_141 hard-reject; iron11 v35 aligned worse; pool-T blend pending

- `MODEL_BOTH_141`: new iron column differs from E235 (iron rms 5.5579, max 22.7) and time column rms 0.5875 -> doubly high-risk; do not submit.
- Iron11: v35 aligned dev0 21.2139 vs incumbent 20.3162 (worse); other aligned/raw variants only have feature-mean logs so far, no gain indicated. Iron remains closed.
- `lineT_blend2.py` / `pool141_dev.npz` are part of the new 40-expert pool-T evaluation; no result yet. Monitor only.
- Risk-adjusted probes unchanged: W75 (0.166), W75_141_TABPFN/W75_TABPFN (~0.147-0.151), SPOUTv2 (0.440); E235 floor; no auto-submission.
## 116. 2026-10-04 23:00 CRITICAL audit of FINAL_A/B/C: iron all-fold positive, time only mixed-sign vs parent

- FINAL_A/B/C tickets verified: QA clean, hashes match README; deterministic two-build claims.
- **Iron component is genuinely all-fold positive vs W07 parent** (official-formula dS): dev0 +0.0028, dev1 +0.0119, dev2 +0.0047, mean +0.0064 (quant_aligned+small_raw @w=0.2). This is the strongest local result in the final package.
- **Time component is not all-fold positive vs the W07 parent.** The README's R2 gains (+0.0013/+0.0029/+0.0003) are measured relative to the SELF181 median, not to the parent. Direct parent comparison:
  * SELF181 median: dev0 -0.0167, dev1 +0.0177, dev2 +0.0268 (mean +0.0093, min -0.0167)
  * R2 (0.90*median+0.10*TabPFN2.5): dev0 -0.0154, dev1 +0.0206, dev2 +0.0271 (mean +0.0107, min -0.0154)
- Combined net dS vs parent: FINAL_A -0.0126/+0.0324/+0.0317 (mean +0.0172, min negative); FINAL_B -0.0139/+0.0296/+0.0315; FINAL_C -0.0167/+0.0177/+0.0268. All are mixed-sign.
- Deployment rms vs E235: FINAL_A time 0.6064 / iron 1.0284; FINAL_B time 0.6571 / iron 1.0284; FINAL_C time 0.6571 / iron unchanged. Large redistributions; historical large-change record 0/4.
- Decision/recommendation: under the highest-score rule, E235 remains a safe floor. If probes are used, the cleanest high-information probe is an **iron-only ticket** (new iron blend + E235 time), because iron is the only all-fold-positive component. FINAL_A is the high-upside combined probe but carries the dev0-negative time risk; FINAL_B/C are time-only probes with the mixed-sign caveat. No auto-submission.
- A correction note was appended to `Z:\HANDOVER_SUBMIT\README_SUBMIT.md`.
## 117. 2026-10-04 23:20 Fresh 141/40 expert regeneration completed

- `REPRO_RUN40_FRESH_s0..s3` and `REPRO_RUN141_FRESH_s0..s5` finished without errors, regenerating the 40 new pool-T experts and the 141 kit experts from scratch. `end2end_fresh_check.py` exists for the final hash comparison.
- No new candidate/ticket/receipt; this is reproducibility verification only.
- FINAL_A/B/C audit correction stands: iron is all-fold positive, time is mixed-sign vs parent; recommend an iron-only probe for the clean test; E235 floor; no auto-submission.
## 118. 2026-10-04 23:55 NEW BEST risk-adjusted candidate: SUBSET80 blends (all-fold positive vs E235, iron unchanged)

- `SUBSET80` tickets blend the current official E235 time column with the median of 80 experts chosen by top |corr with E235 residual| (selection range 0.010-0.012, i.e. very flat). Iron is byte-identical to E235.
- Direct verification against the **E235 fold predictions** (`E235_WarmExpertSharpness__fold/predictions.npz`; valid_idx matches the dev folds and truth matches labels):
  * `SUBSET80w15`: time rms vs E235 **0.0977**, local dS dev0 +0.0013 / dev1 +0.0051 / dev2 +0.0092, **mean +0.0052, min +0.0013**.
  * `SUBSET80w20`: rms **0.1302**, dS +0.0016/+0.0066/+0.0118, **mean +0.0067, min +0.0016**.
  * `SUBSET80w30`: rms **0.1953**, dS +0.0022/+0.0094/+0.0167, **mean +0.0094, min +0.0022**.
- Ticket reconstruction matches the formula to 4.8e-7; QA: 322 rows, ids in order, iron byte-identical, only result.csv.
- Robustness: full 181-median blends are also all-fold positive at w<=0.35, and k141/k181 subset medians are positive at w=0.30; the SUBSET80 version simply improves the margin and lowers rms. The correlation-based selection is nearly flat, so this is mostly a property of the self-trained pool, not a sharp selection edge.
- These are the best risk-adjusted probes found: all-fold positive vs E235, iron unchanged, time rms 0.10-0.20 (W07b successfully transferred at 0.251; large-change failures were >=0.55).
- E235xmed18130/18135 (full median blends) are similar but have weaker dev0 margins (w30 min +0.0003; w35 min +0.0002) and slightly higher rms; SUBSET80 dominates them risk-adjusted.
- FINAL_A/B/C remain more aggressive/confounded: FINAL_A has higher mean (+0.0172) but dev0 negative from the time component; FINAL_C is time-only pure median.
- Recommendation: under the highest-score rule, use `SUBSET80w30` (highest expected) or `SUBSET80w20/w15` (lower risk) as primary probes; keep E235 as the floor. No auto-submission.