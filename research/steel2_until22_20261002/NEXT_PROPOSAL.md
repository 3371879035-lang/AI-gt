# Current feedback and next frozen learning mechanism

REVIEW_37 recomputes all eight observed-input predictive-coding runs against
same-fold/same-recipe W07 and binds source, prediction and curve hashes. All eight
lose that local parent. The PC/no-inference training contrast is mixed: MLP
-.005554/+.175141, Attention -.137569/+.051017. Input reconstruction, latent and
response movement, and energy descent are real. They are insufficient evidence
of Time accuracy. K1 equals K0 because the initial response partial gradient is
zero; later response steps move. No query-based inference-step selection occurs.
Unmasked fit/query errors remain about5.6-7.3 seconds; corrupted-fit risk is a
different diagnostic. Do not rotate this failed recipe's K, masks, weights/seeds.

Batch38 changes latent learning rather than inference parameters. Independently
written TANGOS-inspired specialization/orthogonalization penalizes exact hidden
numerical-input Jacobians. A MLP and field Attention each receive a same-init
physical-task-only control. Sixteen latent units learn a correction to current-fit
ridge logtrend under positive physical Time L1; no reconstruction or corruption.
Eight sampled units and32 fit rows per minibatch bound derivative cost. Nominal
spout is a task input but never treated as a differentiable ordinal variable.
All encoder/head weights and statistics are current-fit only; the outer refit
rebuilds its trend/stats and uses inner-selected epochs. Iron stays its parent.

Eight pilots on two reused development folds are tested/frozen for dispatch using
the existing daemon after source/aggregate publication. Effects are unknown.
The eight engineering contracts check Jacobian formulas, second-order updates,
zero-gradient safety, actual MLP/Attention learning, causal controls, no query or
parent-Time fitting, inner checkpoint/refit/reload, category/budget/cancellation.
They do not prove improved accuracy or organizer acceptance. Paper/repository
ideas were read online; no code/data/weights were downloaded or executed.

Primary architecture sources: https://arxiv.org/abs/2303.05506 and
https://github.com/alanjeffares/TANGOS (Jeffares et al., ICLR2023). Our positive
physical risk, numeric-only derivatives, skip trend and bounded subsampling are
custom adaptations, not a full benchmark or paper learning-system reproduction.

Codex reads actual feedback and authors tested/frozen source; the local daemon
executes. Policy mutation/replay reorders known observed nodes using history
prefixes and is scheduling evidence, not independent worlds or arbitrary model
codewriting. No local score is compared with official96.513/96.5134. No reliable
new candidate yet. Preserve the21:00 freeze priority and22:00 dispatch cutoff,
finish active own jobs afterward and deliver honestly. Other AI progress remains
untouched, worker threads1 and5GB RAM reserve with CPU headroom.
