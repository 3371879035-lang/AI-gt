# Dream-RSI / RRSI research trace (2026-09-30, night session)

Goal: improve on the frozen champion **T2** (iron WMAPE 0.035057, time WMAPE 0.034711, official score **96.5116**)
without weakening it; every candidate must pass a pre-registered gate before it may be submitted.

## 1. Evaluation protocol (pre-registered, used for every candidate)
- 15 partitions = 5 folds x 3 seed groups over the 2065 train rows that carry a stitched six-seed parent:
  - selection = seeds 1-2 (10 partitions), confirmation = seeds 3-4 (10), **held-out test = seeds 5-6 (10, never used before)**.
- Gate: >= 8/10 better in each level, `|mean level shift| < 0.01 s`, and (for a submission) mean delta <= -0.05 s (S4 bar).
- Level predicate matters: the official metric follows `delta_time_wmape ~= 0.001055 * |level shift (s)|`
  (fitted on 5 official receipts, R^2 = 0.902), i.e. **1 s of level shift costs ~0.053 score points**.

## 2. Dream-RSI engine (`driver/dream_engine.py`)
Loop: generate a *world* (mutated recipe / loss / architecture / training hyper-parameters) -> train with the real recipe
(2-seed averaging, 4-seed for "promising" axes) -> score on the 3 dev folds -> **ban an axis after two 0/3 results**,
promote a world only at 3/3 folds and <= -0.005 s -> promoted worlds are then gated by `driver/gate_promoted.py`.
224+ worlds were tried; 12 were promoted; **0 passed the level predicate**.

## 3. Mechanisms tried and verdicts
| mechanism | result |
|---|---|
| pool aggregation (equal / median / trimmed / weights) | official 3/3 regressions; shape changes do not transfer |
| T2 deep-dive: `T = w*MDV2 + (1-w)*mean6` with level-neutral pool augmentation | w=0.7 -> -0.031 s (level clean, frozen as `T2W07b`); w>=0.8 -> -0.047..-0.059 s but level 0.05-0.07 s -> FAIL |
| predictive-coding state iteration (3 independent ablations) | energy falls 23%, outer loss unchanged (K=3 vs K=0 <= 0.0005 s) |
| RRSI-style reliability weighting | negative 3/3 |
| kernel correction (iron / time residual) | iron 0/6 on the true parent (proxy pass was an artifact), time 0/3 |
| target/world mutations (log_time, huber, aux_pinball, pair_attention, bivariate, both, iron) | all diluted or banned; `huber` best single-fold -0.013 s but 0 gate passes |
| two-stage boosting (ratio target) | +0.048 s, 0/3 |
| retraining-drift study | per-expert mean|dt| 0.49 s but assembled 0.046 s (environment, not randomness; seeded retrain is deterministic) |

## 4. Deliverable
`参赛团队编号-求放过-复赛-队长姓名/` contains the frozen T2 model artifacts, code, PDF report and this trace.
Authoritative reproduction: `python run.py` -> `result.csv` sha256 `1716f4bad0db4424c33f5f97356b4a17241df95da66eaed946729a70f678837a`
(= the submitted file, bit-identical).

## 5. Contents
- `driver/` - every script used tonight (engine, gate, T2 deep-dive, world evaluators, retrain studies)
- `ledgers/` - `worlds.jsonl` (all worlds), `gate_ledger.jsonl` (promoted-world gate results), T2 deep-dive ledgers, pool-eval ledger
- `worlds/` - predictions of the promoted (3/3 fold) worlds
- `logs/`, `DASHBOARD_OVERNIGHT.md`, `MORNING_PLAN.md` - running trace and the pre-committed decision tree
