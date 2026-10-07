# Learned-support retrieval V29

TabR-inspired shared label-free keys and squared-L2 retrieval, with reference
label embeddings plus a function of query-minus-reference keys. Primary source:
https://arxiv.org/pdf/2307.14338 Section3.2 eq4-5 and AppendixA.1/A.3;
https://github.com/yandex-research/tabular-dl-tabr/blob/main/bin/tabr.py.
This is a from-scratch local adaptation, no external weights or data.

Unlike the old raw-neighbor context models, dynamic top-k is over the entire
legal FIT memory in the current shared 16-D key space. Its indices are discrete,
not differentiated. Selected distances and values receive gradients. Fixed
support uses the same initial encoder and neighbors throughout training, while
current keys still determine weights. Label-only vs key-difference values start
from identical tensors; the difference module's last layer starts at zero.
Input-only has the same encoder/predictor, but unused retrieval modules are not
extra learning/capacity. Thirty-two neighbors, 32-D row state, lr.002,120 complete
FIT exposures, original-unit MAE normalized by FIT means; no parameter grid.

Each FIT row excludes its own actual memory ID both in optimization and FIT
metrics, including duplicate-feature rows. Memory is canonically sorted by ID
only to resolve exact distance ties, not to produce a temporal feature. Every
held-out ID is absent from the whole memory and upstream teacher FIT. Other FIT
labels are lawful training supervision; this is not the old episode-level
support-teacher honesty protocol. Memory labels must not affect key/search
inputs. FIT affine statistics and categorical vocabulary only; unknown category
sentinel, no query batch statistics. Full FIT memory is a private model artifact.

Raw22 independent dual never reads parent slots. Time uses lawful row-excluded
FIT OOF T2 offsets and same-FIT query teacher, no deployment weights in folds;
old Iron exact, zero delta actual T2. Only own-inner selects completed steps
0/20/40/80/120; fixed refit physically ignores selection. Hash/control gate before
separate outer metrics. Development folds reused, original689 not search reward.

Dynamic difference-PC is a protected feedback branch. The same pre-state FIT
feature reconstruction loss (.01) and initial tensors are used for its non-PC
control. Shared query/memory state is corrected twice through a linear decoder
energy with .25/(1+||W||_F^2); no query labels. Real energy reduction/neighbor
turnover is engineering evidence, not an official score or generalization proof.

Exact actual V28 direct Attention/PC plus strong T2/forest controls. Own-fold
Bayesian feedback orders unseen finite PC origins, not outer/official reward.
Observed-tree replay, correlated histories, finite exhaustion and uncalibrated
controller noise-floor disclosed; no full Dream-RSI/RRSI paper claim.
