# V5 Expert-Token Dream Reflection (2026-10-05)

## Run identity

- Run: `D:\AI+钢铁4\research\overnight_cpu_20261005\gpu_ctes_dream_v1_runs\runs\run_20261005_132810`
- Status: `COMPLETED_RESEARCH_ONLY_NO_GATE`
- Source SHA256: `21c40d26438fe0ca962b4f55f2a9bbc46442af87d6c052156b63f55a41073015`
- Data SHA256: `bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841`
- Freeze: 13 experts, nested OOF tokens, 8 CUDA workers; the freeze records no outer-valid labels, test labels, official feedback, or external pretrained weights.

## Was model-owned Dream actually executed?

Only partially. The run did execute a measured feedback gate: each dev has four segment records, the decision sequence is `branch → branch → branch → stop`, and the failure counter advances from 1 to 4. That is a real branch/stop controller trace. It does **not** establish a learned model that dreamed and adaptively scheduled architecture experiments. There is no policy-state/logit/update artifact in the run directory. More strongly, each dev’s chosen architecture lists form a fixed permutation of architecture IDs 0–15 across four segments, and all four trials in each segment have identical inner gains/rewards. This pattern is consistent with a predetermined partition and metric-invariant scoring, so `selection_used_for_next_segment` is unproven and marked false in the JSON.

## Fold metrics

| dev | selected architecture | selected inner gain (iron, time) | outer parent WMAPE (iron, time) | outer candidate WMAPE (iron, time) | outer gain (iron, time) | dual-positive |
|---:|---|---|---|---|---|---|
| 0 | arch 2 `{'pool': 'gated', 'dim': 8, 'merge': 'split', 'interaction': 'none'}` | `[4.954596906359132e-09, 7.565628776240452e-09]` | `[0.03770009776781115, 0.037377216251980185]` | `[0.037700098007917404, 0.03737723082304001]` | `[-2.4010625432335786e-10, -1.4571059823997867e-08]` | `False` |
| 1 | arch 0 `{'pool': 'gated', 'dim': 8, 'merge': 'shared', 'interaction': 'none'}` | `[7.119616299289255e-09, 4.505742771943044e-09]` | `[0.03742535621036509, 0.035537145973854926]` | `[0.03742534667253494, 0.03553713113069534]` | `[9.537830150674331e-09, 1.4843159583388665e-08]` | `False` |
| 2 | arch 13 `{'pool': 'attention', 'dim': 16, 'merge': 'shared', 'interaction': 'product'}` | `[1.7034079702327176e-10, 1.1893320210620839e-08]` | `[0.03703477346715204, 0.03659322431700424]` | `[0.0370347835123539, 0.0365932360291481]` | `[-1.0045201857822317e-08, -1.171214385892183e-08]` | `False` |

The outer gate therefore fails: dev0 has both gains negative, dev1 has numerically positive outer gains on both targets but the run still records `both_positive=false` (so the gate includes more than a raw outer-sign check), and dev2 has both gains negative. The recorded selected inner gains are near 1e-8 and are not reliably dual-positive. Every dev reports four failed segments.

## Why there is no ZIP

`candidate_zip_created=false`, `all_three_dual_positive=false`, and `official_score=null`. The run is explicitly research-only. Packaging or submitting this output would turn a failed/metric-invariant experiment into an unsupported candidate, so no ZIP was generated.

## Scientific conclusion and failure reason

This run does not show that expert-token cross-attention is useless. It shows that this particular v5 run could not separate its architecture trials and could not pass the three-fold dual-target gate. The branch/stop feedback was recorded, but learned Dream scheduling was not demonstrated. The fixed architecture permutation and identical within-segment rewards are the main diagnostic finding: before another scientific run, the controller must prove that measured gains change the next allocation and that each candidate produces distinguishable outputs/metrics.

## Next step

Stop this v5 line pending root review; preserve its source, checkpoints, hashes, and aggregate evidence. A future run needs a new freeze with persisted policy logits/optimizer/RNG and per-segment update hashes, an assertion that next-segment choices depend on prior feedback, and an invariant rejecting identical candidate gains unless independent predictions are verified distinct. Reapply nested OOF and same-FIT parent controls. Only a run with all three folds dual-positive should be admitted for packaging; this run must not be submitted.

The reflection is aggregate-only and uses no test labels, official feedback, or external pretrained weights.
