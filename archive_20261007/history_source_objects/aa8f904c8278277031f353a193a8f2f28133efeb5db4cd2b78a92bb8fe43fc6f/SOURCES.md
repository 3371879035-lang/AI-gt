# Primary sources checked 2026-09-22

- Official task: https://www.aicomp.cn/tracks/tracks-1/4177.html (successfully opened). Confirms WMAPE and result.csv ZIP naming. Page still describes original time series. V2 schema is determined by provided README(1).txt and data_dictionary(1).xlsx, not that old time-series text. The tracks-6 alias and notice5248 could not be fetched in this turn; do not claim new schedule/rank from them.
- CatBoost regression objectives: https://catboost.ai/docs/en/concepts/loss-functions-regression — MAE, RMSE, MultiRMSE are different training objectives. All validation uses original-unit official WMAPE, including log-target models.
- https://scikit-learn.org/stable/common_pitfalls.html — train-only preprocessing and avoiding leakage.
- https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html — selection requires separate evaluation. This study uses development OOF + protected confirmation, not full nested CV for the entire 40-config search.
- https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.SplineTransformer.html — B-spline feature basis. Our residual model is our own sequential regression design, not a first-principles simulator.
- https://arxiv.org/abs/2204.02169 — predictive coding fast/slow inspiration; reused B5PC conditional Ridge reconciliation is NOT a complete reproduction of the paper or a proof of successful denoising.
- https://arxiv.org/abs/2106.11959 — feature tokenization/attention inspiration. Small feature-token model here trained from scratch, not external pretrained weights or full paper reproduction.

All empirical numbers in the report must come from results/*.csv/json/npz, not these references. No source provides an official score for our new outputs.
