# 2026-10-05 model-led Dream / GRPO reflection

## Actual completed segments

| segment | mechanism | first outer result | decision |
|---|---|---:|---|
| stack_w07_oof_v1 | frozen W07 + V20Y + soft-tree convex stack | iron -0.000202, time -0.000080 | stop |
| dream_gami_transport_v1 | GAMI interaction embedding to parent latent | iron -0.0000167, time +0.0000037 on inner gate | stop; asynchronous targets |
| grpo_architecture_search_v1 | learned categorical policy over raw/derived/cross views and trunks | research-only final WMAPE [0.4204,0.3640] | blocked; not parent-relative |
| grpo_parent_adapter_v1 | six-round GRPO parent-relative MLP adapter | dev0 iron -0.001060, time -0.002277 | stop |
| grpo_pair_graph_v1 | GRPO shared/split pair-edge graph from scratch | dev0 iron -0.020996, time -0.034583 | stop |
| grpo_pool_outer_v1 | GRPO expert-node and aggregation topology | iron strongly regressed on all checked folds | stop |
| catboost_parent_latent_v1 | fixed CatBoost nonlinear parent-relative latent residual | dev0 iron -0.000519, time -0.000897 | stop |

## Causal interpretation

The failures are not explained by insufficient seeds, epochs, or CPU/GPU throughput. The common failure is that a learned correction is fit from noisy parent residuals whose sign and target coupling do not remain stable on a sealed fold. Searching a larger architecture grammar, pair edges, or expert subsets makes the policy discover training-fold winners but does not create a synchronized iron/time signal. The current W07 capsule is a research reference rather than the submitted champion, so none of these local deltas is an official-score claim.

The model-led loop did run: candidates were sampled, group-relative rewards were computed only from official training labels, policy logits were updated with saved old log-probabilities and KL/clipping, and each failed segment changed the next direction. It did not produce a passing candidate. The correct action after four-plus independent failed families is to stop broad structural search, preserve all evidence, and only resume after a new data source or a protocol-correct parent capsule is available.

No test labels, official receipts, external weights, online inference, or future values were used. No ZIP was created by this overnight line.
