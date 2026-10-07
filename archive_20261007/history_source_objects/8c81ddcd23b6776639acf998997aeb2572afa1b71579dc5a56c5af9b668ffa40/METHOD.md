# Alternating table context V30

Primary TabPFN-2.5 model report, Section3 Architecture:
https://arxiv.org/html/2511.08667v2
https://github.com/PriorLabs/TabPFN/blob/main/src/tabpfn/architectures/tabpfn_v2_5.py
Author report describes feature/sample alternating attention, groups of3,
MLP regression encoders and learned thinking rows. This is an independent,
small local adaptation trained from scratch on official FIT labels. It is NOT
TabPFN-2.5 inference, its released weights, its broad synthetic-prior pretraining,
or an expected reproduction of its benchmark strength.

Seven groups of3 continuous fields, a categorical field token and a masked
target token use32-D states. Two distinct blocks alternate feature attention
inside rows and row attention within feature groups. Support/thinking states
attend only support/thinking; each query attends that context and itself, never
other queries. No row-position embeddings; actual IDs only exclude/verify roles.
Four learned thinking rows are latent parameters, not extra labeled samples.
Feature-only vs alternating, alternating vs thinking, and thinking vs thinking-PC
are paired mechanisms. All allocate identical tensors and use identical actual
FIT episode sequences and budgets, but disabled modules are not extra active
capacity. PC changes the initial latent function, not tensors or auxiliary loss.

The PC branch corrects numerical token states twice with a shared32-to3 linear
decoder and .2/(1+Frobenius^2) step; categorical/label/thinking tokens are not
reconstruction targets. All controls share FIT reconstruction weight.01.

Each320-update optimizer run samples32 distinct FIT query rows and up to96
disjoint FIT support rows. Only those support official targets enter input.
FIT normalization uses the entire FIT partition, including its target means;
this is ordinary supervised parameter training, not end-to-end episode-teacher
honesty or a foundation-model pretraining claim. Context targets are centered
raw official Time/dual values, never support OOF residuals or teacher channels.
Time uses lawful row-excluded FIT OOF only as each query's output offset; direct
uses raw22 and physically ignores both parent slots. Held-out IDs are absent
from all memory and upstream teacher FIT. Old Iron exact; zero Time exact T2.

Inference averages2 pre-fixed FIT-only random support panels of up to96 rows;
all held-out queries use the same panels independent of query group/ordering.
FIT diagnostics use canonical64-query chunks and exclude ALL chunk IDs from
both panels and every support-state update. They are supervised FIT diagnostics,
not independent validation. Context size is fixed across train/inference and
does not claim to expose the entire2754-row deployment table in each pass.

AdamW lr.001/decay.0001, original-unit normalized MAE, no parameter grid.
Own-inner selects completed0/80/160/320 updates only, before blind outer refit.
No outer target is supplied to worker/model/optimizer. Raw22 input-only/direct
and actual V28 neural plus actual strongest T2/forest controls remain measured.
Development folds reused; original689/official scores not search rewards.

Codex diagnoses mechanisms; the finite Bayesian surrogate absorbs actual own-fold
inner feedback to order the two protected PC origins. Observed-tree replay only;
finite exhaustion is not a learned stopping policy. Related histories and
uncalibrated controller noise-floor remain limitations. Not full Dream-RSI/RRSI.
