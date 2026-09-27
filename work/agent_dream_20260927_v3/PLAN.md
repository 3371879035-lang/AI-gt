# R16 continuation: conditional channels and output-link mechanisms

User authorized continued resource-driven parallel structural research. This is a bounded extension of the existing fit/predict and dispatcher flow; earlier authorization covers implementation and experiments, so no additional approval loop. No RL, external API, GPU rental or competition upload. Preserve all historical source and official pointer.

Two proposals after R14/R15 feedback:

- Port-conditional pressure/pair channel readout on the shared exact Product architecture. Compare original Product, port offset only, and port-conditional channel weights. Previous spout-specific P-splines do not establish this neural mechanism's value; this is a related structural hypothesis, not the first use of spout information.
- Softplus output link on the same additive Product backbone. Median initialization and local derivative match the original exponential link, but global curvature differs. This is a link ablation, not an assertion that exponential output is wrong. Prior raw/log spline work is already known and is not rerun.

Motivation: R14/R15 learned sparse attention failed to surpass Product even after preserving the inner topology; full-size R09 advantage did not persist. Existing reused dev0 Product residuals vary with spout and pressure. This is adaptive development evidence only; it cannot serve as an independent confirmation.

Protocol: old dev0 + dev1, seeds260927/260928, exact same-fold MDV2 and fresh Product references; fixed .5 MDV2 + .5 Time expert with unchanged Iron. Four mechanisms (control, softplus, spout_offset, spout_channels), two seeds and two folds: 20 scheduler jobs including four reference replays. Fit/early-stop/normalization/gate statistics training-only. No eval labels or eval features for fitting. No width/epoch sweep.

Selection rule frozen before results: aggregate paired per-seed/fold deltas and equal-seed prediction means; if a non-control mechanism improves the pooled same-row Product score, evaluate that mechanism on the already frozen sensitivity0 full2065 contract with both seeds and a verified same-contract MDV2 cache. Report each fold and baseline/offset contrast. A tiny development gain is not an official-score prediction or automatic submission recommendation. If none improves, record the failure and design a child only when curves supply a specific falsifiable reason; do not combine failed branches merely to fill CPU.

One resource scheduler, one compute thread/job, reserve2.5GiB/two logical CPUs, no worker-count cap. Current conversation research agent authors hypotheses from recorded feedback and changes code; fitted predictor is not an autonomous code-writing agent. Historical replay has not demonstrated policy superiority. Test subset/order and audit traces; do not claim searching faster from zero-AUC replay.

Checks: exact control predictions; zero-initialized conditional head; output positivity and matching initial slope; no evaluation-state dependence; same labels/rows/seeds and source hashes; independent scalar recomputation from NPZ; preserve git bytes and source snapshots. Publish code and compact evidence to codex/massdream-v2.
