
## Official receipts log (RECORDS ONLY -- never subtracted from any local number)

| date | candidate | iron WMAPE | time WMAPE | total | note |
|---|---|---|---|---|---|
| 09-27 | ProductAugmented_322 | 0.035057 | 0.034810 | 96.5067 | champion at the time |
| 09-28 | T1_4seed_ProductTime | 0.035057 | 0.034766 | 96.5089 | +0.0022 vs champion |
| 09-28 | T2_6seed_ProductTime | 0.035057 | 0.034711 | 96.5116 | current best |
| 09-29 | R20_OOF5_Iron+ProductTime | 0.035115 | 0.034810 | 96.5038 | iron degraded |
| 09-29 | R25_RG12Ratio32 (codex) | 0.035057 | 0.034839 | 96.5052 | time degraded |

### Discriminator note (local sign pattern vs receipt)
- locally mixed-sign candidates (codex residual/ratio family; R20 iron) -> official regression or nothing.
- locally cross-fold consistent, small amplitude (T2, t ~ -0.1..-2) -> official small gain.
- locally cross-fold consistent AND |t| >= 2 (T5_best_r400, T4c) -> NOT YET TESTED; this is the next experiment.

=== 2026-09-29 晚 官方回执（platform 报告，独立记录，不参与本地比较） ===
求放过_T5_union29_322_submission.zip   : split=synthetic_round2_v2 n=322 iron_wmape=0.035057 time_wmape=0.034763 answer_sha=ef2a5fa9... score=96.5090
求放过_T5_union29med_322_submission.zip: split=synthetic_round2_v2 n=322 iron_wmape=0.035057 time_wmape=0.034789 answer_sha=ef2a5fa9... score=96.5077
对照：T2 time_wmape=0.034711 score=96.5116（当前官方最佳）| T1=0.034766/96.5089 | ProductAugmented=0.034810/96.5067 | R25_RG12Ratio32=0.034839/96.5052
本地折证据 union29 pooled=-0.0376s -> 期望 +0.0074 分，实际 -0.0026 分；union29med pooled=-0.0365s -> 实际 -0.0039 分。

=== 2026-09-29 official receipt (3rd) ===
T5_A4_final_322_submission.zip : time_wmape=0.034732  score=96.5106   (T2 = 0.034711 / 96.5116)
=== V-shape law fitted on the five official points ===
delta_time_wmape = 0.001055 * abs(mean_shift_seconds) , R2=0.902  =>  1 s of mean shift costs 0.053 score points
A4(-0.0254)->+0.000021 ; T2(0)->0 ; union29(+0.0728)->+0.000052 ; union29med(+0.0542)->+0.000078 ;
ProductAugmented(+0.0943)->+0.000099 ; R25(+0.1142)->+0.000128
Conclusion: official optimum of this family sits exactly at the T2 Time column; per-sample shape differences contributed ~0
(A4 centered deviation 0.099 s produced no measurable effect). All three locally-positive candidates failed to beat T2 officially.
=== 2026-10-01 official receipts (4 tickets, codex/five-candidates-20260930, commit 83cd9bb) ===
2494b5ae  T2W07b(train-time corrected) iron 0.035057 time 0.034684 -> 96.5130 (+0.0014 vs T2) ** NEW OFFICIAL BEST **
92e58bfb  iron k=3.5 + W07b time      iron 0.035062 time 0.034684 -> 96.5127
7bf9159a  iron k=3.5 + T2 time        iron 0.035062 time 0.034711 -> 96.5114
dc1e2532  narrow_c41                  iron 0.035057 time 0.034809 -> 96.5067
1bc08ff8  deep_c238                   iron 0.035057 time 0.034964 -> 96.4990
Conclusions: (a) level-neutral SHAPE change transferred positively for the first time (local -0.031 s -> official dMAE ~ -0.0034 s => transfer ratio ~21%);
(b) iron k=3.5 extrapolation was slightly NEGATIVE (0.035057 -> 0.035062): the proxy direction did not transfer -> stop iron extrapolation;
(c) narrow/deep world members both regressed officially, matching the four-level gate verdict (their residual level violated the 0.01 s predicate).


=== 2026-10-03 official receipt (DeepSeek line) ===
求放过_unc_s125_k175 (our max-greedy stack): iron 0.035066, time 0.035090 -> score 96.4922
- official dMAE vs T2 = +0.0479 min (a REGRESSION), while its local dMAE was -0.1431 (transfer = -0.33, i.e. inverted).
- the iron k=1.75 lever also hurt (0.035066 vs 0.035057).
- lesson: fold-optimised / negative-weight stacks do NOT transfer; the local ranking inside the greedy family was meaningless.
- restore plan: re-submit the known-good W07b artifact (zip 7a73bdc3..., score 96.5130) if the platform keeps the last submission.

=== 2026-10-03 official receipts (codex tickets E235 / E217, user-submitted) ===
E235_WarmExpertSharpness_FullRefit : iron 0.035057 time 0.034671 -> 96.5136  ** NEW OFFICIAL BEST ** (zip 010e0e6acd4cf612dd646fa9c77d6196f9af3f22444b02a343c8891a15cd4d7a, csv 0208ac203b37fc23c09905620287097567e9c78e555d4c6b0eb13d61c8c4c52c)
E217_CorrectedPooledControl        : iron 0.035057 time 0.034776 -> 96.5084  (zip 6a068fc87c4e39208af7db4a410eecc079e6c5cfa3cbf53113d709ba7feedc17)
- E235 local dMAE vs W07 parent: +0.002209 (first order) / -0.0087 avg (recheck) -> official +0.0020 vs T2. Same noise-scale story.
- receipts archived by codex at D:\AI+钢铁2\research\20261002_until22\OFFICIAL_RECEIPTS_20261003.json
- Leaderboard (user screenshot, 10/2): #1 96.5361, #2 96.5272, #5 96.5181. Gap from our best = 0.0225 = 1.3% relative error on BOTH columns.
- Transfer law update (7 official points): |local dMAE| >= 0.025 s -> 0-for-6 official (regression or zero). Only <=0.02 s small anchored perturbations ever transferred. unc -0.1431 -> 96.4922 is the extreme case.
- Iron column frozen at 0.035057 since 09-27 in EVERY receipt (ours and codex's) = 6 days untouched, 50% of the score. Highest-value unexplored lever.
