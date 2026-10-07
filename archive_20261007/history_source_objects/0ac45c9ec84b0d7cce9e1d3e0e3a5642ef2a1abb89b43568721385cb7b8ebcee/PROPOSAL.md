# Encoder-conditioned FIT episodes V37

Primary MAML source: https://proceedings.mlr.press/v70/finn17a/finn17a.pdf
Algorithm1 and equations1-3 motivate a support gradient step followed by the
gradient of a held-role loss through that step. This is supervised regression,
not RL. Only this competition's lawful training FIT is used; no outside tasks,
data, pretrained weights, foundation priors or synthetic prior pretraining.
Repeated episodes of one table are NOT diverse independent meta-learning tasks.

Actual V35 conditional-head deletion did not remove target memorization from
the learned encoder. V36 label-role separation reduced late independent-direct
overfit but completed inner remains only about93.0-93.2; residual early gains
failed frozen outer (-.018567/0/-.067985 for the finite winner versus strong).
These are valid negative evidence, not proposed or official scores.
Do not rescue either recipe by more steps/seeds/ridge/width.

History already contains evening support_adaptation_v17: three gradient steps
in a query-local nonlinear tanh HEAD, meta-gradient into fixed encoder/initializer.
It also contains local/global differentiable posterior heads and V35 head deletion.
The new adaptation changes the ENCODER parameter tensor using support-target risk,
then solves the support head again in that changed feature space. The global
initialization is optimized with a second derivative through that encoder update.
This is a limited new risk mechanism, not a first generic MAML/TabPFN/Dream-RSI.

Actual FIT IDs define a seeded label-blind, varying support<=256 and meta-query<=128
partition; no invented time or ID features. Four paired mechanisms:
episodic ridge with fixed encoder during conditioning; support-gradient head only;
support-gradient encoder + head re-solve; numeric-PC encoder version.
All have same allocation/init, own-ID episode schedule and120 whole episode updates,
same AdamW.001/decay.0001, ridge.01, innerstep.05, clipped inner norm2.
No hyperparameter sweep. Same architecture32D/2blocks is retained; explicit
attention math (need_weights=True) enables second backward, never edits old controls.
Both Time/dual lawful own-FIT OOF residual and raw22 independent-dual branches.

For support S, theta'=theta-.05 clipped-gradient of support MAE+.01 reconstruction;
target units come ONLY from S. Recompute ridge head from S in theta', score
meta-query Q targets at theta' and update theta through that loss (second order).
Episodic baseline keeps theta, head-only moves the regression coefficients instead.
Normalization uses only full FIT features, not query features/labels. Optimizer
does intentionally see every FIT role's meta-query labels across episodes: not
end-to-end label honesty. T2 upstream was trained on legal full FIT, also not
episode-wise target-independent. Real inner/outer query is excluded from all FIT,
memory and upstream teachers and NEVER enters support adaptation.

At checkpoint, condition once on ALL lawful FIT support and cache changed encoder
tensors/head; no global initialization change during inference. Support count
256 in meta-training versus full FIT at inference is an explicit scale mismatch.
Own-inner chooses completed0/20/40/80/120; residual0 exactlyT2, direct0 conditioned
initial network. Graph/step freeze precedes blind outer. Fixed path never reads
selection. Time oldIron exact. Direct raw22 ignores NaN parent slots.
Float32 query-group shape can cause small GEMM drift (test1e-7 relative/1e-5 absolute);
same-batch serialized inference must remain exact. Gradient motion/energy are
diagnostics, not proof of gain/noise floor. Related dev folds reused;689 closed.

Six actual V36 Time/direct full trajectories, six forests and actualT2 control
gates precede outertruth. Local Bayesian real ownfold feedback orders three PC
origins; finite grammar exhaustion is not learnedstop, equal replay terminals
are not policy gain. Cannot claim official96.53 or a submission before full export.
