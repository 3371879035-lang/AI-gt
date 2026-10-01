# Adaptive local hinge graphs: source preparation

This is a bounded independent MARS-inspired implementation. It grows reflected
hinge pairs by FIT residual screening, compares shortlisted candidates through
actual global ridge refits, then compares and applies actual backward deletion.
Deleting a parent deletes all descendants; the surviving graph retains parent
closure. The intercept and initial affine raw-field functions remain. It does
not merely fit a fixed spline dictionary or relabel a parameter sweep.

The original method generates basis-factor products with learned variable and
knot choices and removes basis terms in a backward pass: Friedman (1991),
[Multivariate Adaptive Regression Splines, Algorithm 2/3](https://www.stat.yale.edu/~lc436/08Spring665/Mars_Friedman_91.pdf),
DOI [10.1214/aos/1176347963](https://doi.org/10.1214/aos/1176347963).
The primary paper's indexed Algorithm 2/3 text was read. Direct PDF retrieval
failed; no complete-PDF-reading claim is made. This implementation uses finite
FIT quantile candidates, screened parents/global refits, ridge stabilization,
and closure-based deletion rather than the original exhaustive search/GCV.

Historical source audit rejected generic protected arithmetic expression-tree
search as a new direction: the 20260924 mechanism report already records actual
expression generation and mutation, although that archive's raw code was not
available here. `sym_time.py` is a fixed symmetric latent formulation rather
than symbolic expression search. V16 uses predefined pressure pairs and fixed
quantile P-spline knots. B009 chooses terms from a fixed bounded formula
dictionary. The new search changes local support, knot and factor ancestry.
The bounded source/document audit did not locate an earlier actual MARS
implementation; it does not establish global novelty across missing archives.
Audit evidence is in `../SYMBOLIC_ORIGIN_PROPOSAL.json`.

Five recipes are supplied, without a depth/knot/seed grid:

| ID | Function origin |
|---|---|
| A_linear_direct | Two positive affine full-target functions, actual weak control |
| A_shared_direct | Shared adaptive local hinge topology, independent Iron/Time coefficients |
| A_task_direct | Independently discovered local function graph for each target |
| A_rate_time | Separate learned rate/Time graphs; Iron equals own predicted rate times own predicted Time |
| A_residual | Raw fields condition a learned log correction to caller-supplied lawful T2 means |

All models expect n-by-24 input: 22 official raw fields and two caller-bound T2
predictions. Direct origins physically ignore the last two columns, even when
they contain NaNs. Only the residual origin uses them as output offsets and FIT
targets. It cannot prove their provenance: the caller must establish lawful
row-excluded FIT means and query-excluding FIT teachers. Stage zero of residual
origin returns the supplied predictions byte-exactly. Other origins stage zero
is an actual full-target affine fit, not T2.

Each raw field is imputed/scaled only on FIT. Candidate knots are FIT quantiles
within current parent support, with minimum support on both sides. Inputs are
bounded after scaling for stable extrapolation; each factor is a nonnegative
one-field hinge. A product cannot reuse a field and has at most three fields.
The default budget is twelve growth rounds, hard-capped at twenty-four; each
successful round adds at most two terms. FIT residual correlations screen
parents and candidate pairs before a small number of actual global refits.
Backward pruning screens deletion groups by current coefficient magnitude,
then **actually refits and compares** their FIT penalized objective. It applies
only improving deletions for a bounded number of rounds. This is a restricted
backward algorithm, not exhaustive optimal pruning. It can reject a proposed
growth pair or keep the previous topology; that is a legitimate FIT decision.

The objective is normalized log-target squared error plus ridge and term-count
penalties. Original-unit two-target WMAPE is recorded at every checkpoint; it
is not the optimization objective. Rate/Time composition is an old coordinate
identity, not a novel claim by itself. Its new component is the adaptive
function topology. Positive outputs use a bounded exponential link, so query
extrapolation can saturate; this numerical guard is not a generalization proof.
`spout_no`, if encoded numerically by the caller, is treated as an official
numeric field here, not a timestamp or sample identifier.

`create(cfg).fit(x, y, selection=None, fixed=None, seed=0)` returns `steps`,
`curves`, `parameters`. `predict(x)` returns positive finite n-by-2 NumPy output.
Steps count completed growth/pruning rounds, not retained terms or epochs.
The entire fixed-budget FIT trajectory is computed before selection labels
choose a checkpoint; selection cannot affect graph search, coefficient fits,
preprocessing or stopping. With `fixed`, selection is discarded before it is
even unpacked. Full refit executes exactly the chosen number of rounds under
the same frozen algorithm. The larger lawful FIT can learn different knot
values and coefficients; outer labels never choose them. The algorithm is
deterministic; different seed metadata is not independent evidence.

`threadpool_limits(1)` encloses fit and predict; no other process is controlled.
The saved artifact retains selected coefficients/graph and aggregate search
events, but clears FIT rows and labels. Ordinary pickle reproduces predictions.
No external data, weights, network, Julia, cloud GPU or additional library is
used. Synthetic engineering tests exercise isolation, graph growth/deletion,
parent closure, finite decode, checkpoint consistency and serialization. They
do not certify legal caller-provided teachers or competition performance.

V7 residual CP's internally selected dev2 loss on blind outer argues against
expanding tensor ranks/epochs without changing the mechanism. It does not prove
all global tensor mechanisms incapable. New results must be compared to their
actual same-fold affine and T2 controls and stronger available previous winners.
The actual C063 local control remains unavailable; no official/local score
subtraction is valid. Development folds are repeatedly reused. Inner gains
still require a frozen label-blind matched refit; high FIT score and discovered
interactions are not grounds to promote a submission. Query/outer targets must
remain physically absent from the worker's optimization inputs.
