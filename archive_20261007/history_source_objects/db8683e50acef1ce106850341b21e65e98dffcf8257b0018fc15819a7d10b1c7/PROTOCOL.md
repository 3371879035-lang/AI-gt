# SOURCE ONLY — conditional Iron-parent lattice

The question is whether conditional nonlinear calibration can modify the strong
legal Iron parent without damaging its local ordering. This is a function prior,
not a claim that Iron must increase with pressure or fuel. No outcome is known.

Both arms serve `max(1e-6, pIron + ownfitMADIron * B(pIron, pressure, fuel) θ)`
and copy parent Time bitwise. `B` is a three-axis hypercube lattice. Parent knots
are own-fit parent quantiles 0/.25/.5/.75/1; the raw `total_press_diff` and
`fuel_rate` knots are own-fit 0/.5/1 quantiles. Duplicate knots collapse
deterministically in BOTH arms (including one-knot constant axes). Missing raw
fields use own-fit medians. There are at most 45 coefficients, no hidden model,
label-derived knot choice, field search or serving target input. These two
conditioning fields were fixed before actual fit: they offer pressure/fuel
context already present in old field models, not asserted physical laws.

Both arms minimize mean physical Iron absolute error divided by own-fit mean
Iron plus `.001 * mean(abs(θ))`. One finite HiGHS LP uses the same epigraph,
positive-vertex constraints, variables, deterministic input order and options.
The coefficient origin is θ=0, exactly the complete parent. The free control
has no order inequalities; the ordered arm adds for every adjacent parent-axis
vertex `scale*(θ_left-θ_right) <= parent_right-parent_left`.
These constrain the TOTAL response, not residual increments. Hypercube
interpolation convex-combines those slopes at every fixed raw-field location;
outside parent support the residual is constant and total slope is one.
Clamping retains monotonicity. Raw-field monotonicity is unconstrained.
The two feasible sets have different capacity by design; variables/penalty/
optimizer are matched. There is no assertion of identical optimizer iterates.

The only two clock states are 0 (strong parent) and 1 (certified fitted lattice).
Inner Iron MAE picks 1 only if it improves 0 by more than 1e-10 t. Time is fixed,
so this ranking is exactly the target-balanced WMAPE-sum ranking on a common
inner set, without using any official score receipt. Own refit reconstructs
medians, knots, MAD and LP from its OWN legal fit data and executes the selected
integer 0/1. Query X/parents only enter prediction; inner y only enters this
comparison. Time labels do not enter the objective or selection. No inner/
query labels enter normalizers, constraints or LP, including during refit.

Proposed first engineering boundary is one exact paired dev0 selection→own
refit through original worker.learning_calls, outer y left NaN and never scored.
Four fit calls total, at most four LPs, 45 seconds and 10000 iterations per LP,
fixed seed 2026100301 (solver does not sample). No sweeps or retries. A failure
to return status0 and primal/KKT residual≤1e-6 fails closed, not a scientific
negative or a reason to extend the solver clock. No actual helper is authorized
or launched by this source package. A subsequent dev1 or outer protocol requires
a separate root decision; all prior development worlds are historically reused.

Before actual execution root must bind current-fit parent ancestry/calibration,
canonical rows and selective TR-only decoder. Never substitute retrospective
full-TR parents into the inner world. Old checkpoint bodies are not loaded here.
Execution adapter must retain audited finite reservations, START PID/create/exe/
exact argv/nonce identity, unknown-model 1.4GiB budget (the old companion .7
profile does not apply), preimport 5.9GiB, runtime 5GiB, native1 and total20/22.
The solver is one bounded native call; guards run before and after it; a future
adapter must monitor RAM asynchronously during that call and terminate only its
own identified worker if reserve falls. Fits exit before serial zero-fit fresh
cold finalization. Selected, terminal and refit models must persist immediately;
first FAILURE remains immutable with subsequent unique attempts. SOURCE does
not claim these production runtime contracts have been executed.

Required real reports: both 0/1 fit/inner curves; matched state1 comparison even
if either arm selects0; LP primal/dual certificate; collapsed-knot counts;
parent-axis total slope minimum/negative fraction in free arm; binding order
constraints separately from positivity; correction magnitude; conditional
field interpolation occupancy; tail/clamp fractions on fit/inner/query X;
own-refit reconstruction; same/fresh cold for every persisted state; unchanged
Time; source hashes/resources/phase timing. Query labels remain unobserved.

If ordered constraints never bind and both fitted functions agree, the intended
shape question is undifferentiated, not evidence for monotonicity. If ordered
loses free or neither improves the parent, STOP this fixed lattice recipe with
no knot/field/penalty rescue. A positive dev0 result is only an engineering
signal, needing separately declared reused-dev1 replication and root candidate
evaluation. No claim of a complete lattice/monotonicity/Iron family follows.
