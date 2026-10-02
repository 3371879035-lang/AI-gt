# Trainable numerical embedding V28

Borrow per-feature periodic-linear-ReLU from Gorishniy et al. Section3.3/3.4:
https://arxiv.org/html/2203.05556v4. This is a local, from-scratch adaptation,
not the author's benchmark reproduction and not a TabPFN pretrained model.

21 continuous official fields independently use four frequencies initialized
N(0,.1), cos/sin(2*pi*c_i*z_i), and field-specific projection into eight ReLU
coordinates. spout_no uses a FIT-only categorical vocabulary plus unknown code.
All affine statistics come from FIT. Existing fixed sin/cos and spline field
representations are acknowledged; they are not this learned frequency module.

Fixed vs learned periodic branches have identical initial tensors and function,
capacity and optimizer-update budget; only whether frequency is optimized
differs. Affine-ReLU is an additional simpler embedding control, with the same
backbone initialization but a different effective function class/active count.
Uncalled affine/attention/decoder parameters remain unused, not extra learning.

MLP flattens the 22 field tokens. Attention adds one two-head feature mixing
block. Attention and Attention-PC have identical initialization and FIT-only
feature reconstruction loss (.01); PC additionally updates 32-dimensional state
twice using a quadratic linear-decoder energy. The step uses a decoder-derived
Frobenius bound, .25/(1+||W||_F^2). No query target or query-fitted statistics.
State energy decrease is an engineering check, not evidence of generalization.

Raw22 independent dual models never read parent slots. Time residual branches
use actual lawful row-excluded FIT OOF T2 and same-FIT query T2 as fixed offsets,
never V12 in-sample or full-deployment weights. Old Iron remains exact. Original
unit MAE/FIT units, lr.002, decay1e-4,120 FIT full-batch updates; checkpoints
0/20/40/80/120 from own-inner only. No parameter/seed/sigma sweep. All graph/step
choices freeze before physical label-blind outer refit and pre-metric gate.

Actual S_time_uniform/S_direct_uniform V25 trajectories and actual T2/forest
controls are required exact. Codex reads curves and structural failures. A local
Bayesian feedback model orders remaining own-fold Attention/PC arms using real
inner results, not outer/official score/original689. Related historical replay,
finite grammar exhaustion, reused development folds and uncalibrated controller
noise-floor are explicit limitations. No arbitrary source self-research claim.
