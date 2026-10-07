# Dream-RSI × RRSI continuation — pair replay audit 2026-09-24

Official best remains **V15 = 96.4431**. No new numbered version is promoted by this audit.

## Purpose

Continue the greedy Dream-RSI × RRSI search after the large 574-configuration round, using exact V15 fold predictions as the anchor. This audit revisits promising Iron interaction descendants rather than ordinary hyperparameter tuning.

## Web-grounded method context

- Dream-RSI: use completed discovery history as a replay simulator to improve exploration policy, while keeping the underlying agent/model unchanged.
- RRSI: keep the edit space open but regularize proposal/selection with history-aware proposals, critic and pruning.

This project uses engineering adaptations of those principles rather than claiming to run the unreleased full Dream-RSI codebase.

## Audit 1 — replay top pair descendants

The strongest pair candidates from the earlier two-fold screen were re-evaluated over all three cached exact-V15 phases, 5 folds each = 15 paired comparisons.

Best result:
- extra interaction: `air_speed × coke_rate`
- pair weight: 0.25
- mean local total-score gain vs exact V15 anchor: **+0.002038**
- positive folds: **11/15**
- worst fold: **-0.001561**
- naive 95% LCB across the 15 paired gains: **+0.000645**

A lower pair weight of 0.10 with the same structure produced mean +0.001989, 11/15 positive, naive LCB +0.000848.

These are small positive signals, not promotion evidence.

## Audit 2 — combine air_speed main effect + air_speed×coke_rate

A compact descendant was then tested as an exact V15 delta:

`candidate = V15_exact + step * (raw_IMQ[UC + air_speed + air_speed×coke_rate] - raw_IMQ[UC])`

The strongest configuration in this audit:
- interaction weight = 0.10
- delta step = 0.50
- 15-fold mean local total-score gain: **+0.002338**
- positive folds: **13/15**
- worst fold: **-0.002647**
- naive 95% LCB: **+0.000800**

More conservative settings also showed 13/15 positive folds, but with mean gains only around +0.0015 to +0.0016.

## Decision

Do **not** publish V16/V17 from these results.

Reason:
- gains are real enough to keep in replay history,
- but the magnitude is far below the project's practical promotion threshold,
- and all evidence still comes from the same 2754 training rows after substantial adaptive search exposure.

This branch is retained as a productive Iron lineage for Dream-RSI replay, with low/medium future budget. It does not replace V15.

## Next search allocation

Increase Dream-RSI budget on:
1. representation changes that can affect both targets,
2. new cross-target latent decompositions,
3. residual structures orthogonal to the V15/V10 additive family,
4. lineage-diverse ensembles whose errors are demonstrably less correlated.

Decrease budget on:
- ordinary tree-family substitutions,
- tiny pair additions around the same IMQ representation,
- weight micro-tuning without a new information source.

RRSI promotion gate remains strict: local breadth can be aggressive; release criteria do not relax.
