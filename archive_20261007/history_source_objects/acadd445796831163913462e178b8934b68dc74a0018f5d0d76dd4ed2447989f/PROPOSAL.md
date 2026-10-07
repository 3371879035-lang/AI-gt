# Independent column compression context V32

Primary author sources:
https://github.com/soda-inria/tabicl
https://github.com/soda-inria/nanotabicl
https://raw.githubusercontent.com/soda-inria/nanotabicl/main/model.py
https://arxiv.org/html/2602.11139v2 Section3 andAppendixA.1/A.2.
Independent small official-FIT-from-scratch adaptation, NOT released TabICLv2
weights or its broad synthetic prior pretraining, no benchmark-strength promise.

Numeric input21 fields uses overlapping groups(i,i+1,i+3 mod21), each linear3→32.
FIT mean/std only, category onehot with FIT vocabulary+unknown and separate32-D
token; category is not fabricated chronology. Learned22 field states, no row/ID
positions. Unlike author RoPE we use learned physical-field identity embeddings.
Support official labels projected32D into every support cell; query cells have
NO label injection. Two induced column blocks:8 learned latent vectors aggregate
only support cells per column and broadcast back to support/query separately.
Query cannot enter aggregation or update memory; this differs from V30 alternating
full grid attention and RBF/GP inducing FIT landmarks.

Then two per-row field attention blocks with2 learned CLS field tokens compress
each row into64D. Support labels are again injected into64-D row states. Two
separate ICL blocks update support from old support only, and query from that
same old support only; query never attends other query or becomes support.
Source-sized heads scaled to32/64D for CPU feasibility, not larger prior learning.

QASSMax formula: projected query times baseMLP(log support count) times
(1+tanh(gateMLP(queryhead))). Fixed 4heads, base/gate hidden64. Init base last
weights0,bias1 and gate last weights/bias0 ensures plain/length/query identical
initial function. This deliberately differs from author's random base init to
make a paired control. Base scaling may be signed (author formula), modulation
lies(0,2); no claim of an always-positive learned temperature.

Five mechanisms: rowonly, induced-column plain, length-scaled columns+ICL,
query-aware scaling and query-aware+PC. Every mechanism allocates identical
tensors; disabled modules are not extra active capacity. PC corrects21 numeric
states before support-label injection via same32→3 decoder and two gradient
steps .2/(1+Frobenius²), categorical/CLS/labels not targets. All have same .01
reconstruction objective; PC isn't extra supervision or fitting query targets.

320updates32FIT-query+up96disjointFIT-support episodes; FITquery y excluded from
support inputs. Whole FIT preprocessing and target units are ordinary supervised
training, not full episode-teacher honesty. Two pre-fixed FIT random panels for
inference. FITdiagnostic64querychunks exclude ENTIREchunk from every panel and
support update. Query-group invariance is algebraic; tiny batching changes can
have <=float32 numerical tolerance, save/load same-call must be exact.

Time output offset only lawful own-FIT rowexcludedOOF parent, initial zerohead
exactT2, oldIronexact. Supportlabels raw officialTime, not OOF residuals. Raw22
directdual ignores both NaNparent slots. Stored private FITmemory cannot publish.
AdamW.001/decay.0001/clip2 fixed; owninner0/80/160/320 selection before blindouter.
Four feedback waves order protected query-aware/PC origins by actual ownfold
inner Bayesian feedback; finite exhaustion is not learned stop. Only observed
history replay, related views/noise-floor uncalibrated/fullDreamRSI not claimed.
Strong actual T2/forest/V28 controls exact gate before any metrictruth.
Devfold reuse explicit, original689/official score not search reward.
