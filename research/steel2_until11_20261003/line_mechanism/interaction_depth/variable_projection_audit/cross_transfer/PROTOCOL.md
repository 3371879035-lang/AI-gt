This is source plus synthetic engineering contracts, not a frozen candidate,
worker smoke, queued run or formal training. No real dataset/model is opened.
All new files live in this cross_transfer directory; B14 bytes are untouched.

The architecture is the existing B14/E250 CP per-field main and pair/triple graph.
The copied profiled_cp_lad.py supplies the same current-fit from-scratch warm40
routine, Time affine raw-target decoder and lawful matching parent Iron.
The copied tensor_anova.py/model_common.py/bounded_lad.py retain their bytes.
SOURCE_BINDINGS.json records actual source-copy hashes and the completed six B14
results/curves read. These old development folds are reused, with no new holdout.

For each actual current fit, seed XOR a fixed constant generates a permutation;
its two complementary halves are sorted local row indices A/B. Block counts and
ordered index hashes are logged; row arrays are not saved. B=sumabs of the
full-currentfit native warm head, including bias, is fixed for all half/full LPs
and body steps. B is fit-label-derived through warm training, not label-independent,
and query labels do not choose it. Original 369 coordinates remain intact.

On shared body design D, head A receives only D[A]/normalized Time y[A], and
head B only D[B]/y[B]. LP normalization weight=ys_Time/mean(full-fit physical Time)
is the same constant in both solves. Transfer risk is the opposite-side absolute
error summed over all fit rows and divided by full-fit physical Time sum.
Every checkpoint deploys the full-currentfit bounded head, independently re-solved
after accepted body updates. Half-heads are not deployed.

Warm training, preprocessing, anchor, target normalization and body initialization
have already seen all fit labels. Thus the transfer risk is another lawful fit
supervision objective. It is NOT an OOF teacher, new holdout, strict sample
exclusion, unbiased transfer-risk estimate or evidence of generalization.

cross_fixed uses identical warm model/split/half solves and full deployment head,
with zero body steps. cross_body may propose at most eight body steps, normalized
radius .1, at most three trials .1/.05/.025. Proposals differentiate opposite-side
errors with both fitted heads stopped. This is not a full implicit derivative or
the envelope derivative of the transfer objective. Each proposal re-solves both
heads and must strictly lower actual transfer risk by >1e-8; the full-fit readout
risk may increase. Rejection restores body/head exactly and stops on fit-only
stagnation; LP failure also restores and raises. No seed/lr/radius/step sweep.

Internal query labels may select native epoch -1, full-head epoch0 or accepted
step prefixes. They do not enter warm fitting, split, head solves, gradients,
budget or proposal acceptance. Fresh refit random-initializes and rebuilds its
statistics on its own actual fit, then attempts only the selected step budget.
Requested budget and actual attempted/accepted steps are logged separately.

Source interface: cross_transfer_cp.fit_predict with the same worker interface
as B14; arm is cross_fixed/cross_body. All architecture/training/proposal knobs
are fixed in DEFAULTS; inconsistent refit settings are rejected. Deployment uses
ProfiledCPModel save/load format. Runtime numpy arrays stay in memory; aggregate
LP certificates/curves contain scalars/lists/dicts only, no raw row arrays.

prepare.py makes one initial resource admission measurement (>=5.9GiB and >=2
estimated spare CPUs), writes source bindings, and copies four files. On a failed
gate, tests defer without waiting. TEST_REPORT.json contains the source hashes,
resource evidence and synthetic contracts; numerical libraries use one thread.
Root must review these exact bytes before any legitimate worker smoke/freeze.
