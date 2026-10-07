# Common-excluded final serving objective (source proposal, no actual fits)

Root-selected pilot: one A/C split per current-fit stage. Reuse dev0 world0
partition identity: selection A=733, C=367; refit sizes are obtained from
validated bindings, never from outer targets. Three complete19 teacher branches
train only A. All preprocessing, internal stopping, teacher shift calibration
and any target-dependent construction must exclude C and inner/outer query.
Each branch has independent rank32 physical HEAD JVP, beta and RMS. Mean Time
comes only from C. No alignment or cross-k sharing is proposed.

Joint arm: minimize WMAPE(mean_w(anchor_w + mean_C * scaled_JVP_w beta_w), y_C)
plus .003/3 sum_w ||beta_w||^2. Exact own-loss control: mean_w WMAPE(branch_w,y_C)
plus the identical penalty. Zero control: all beta=0. The factor1/3 belongs
inside the joint 96-column output design; it does not weaken regularization
to 1/9. If adopting the historical LAD lambda/2 convention, both arms must
be changed together and explicitly report the factor1/2; current contract
uses the root-requested literal .003/3 sum. Solver iterates are numerical
convergence, not selectable epochs. InnerB only selects converged stage0/1;
refit rebuilds its own A/C using the same binding algorithm and applies the
chosen stage. Outer labels are unavailable to fit or selection.

Difference from B16: B16 fits three separate excluded blocks with different
teacher fits, then averages their outputs. No row is excluded by all3. Here
all3 exclude identical C and the loss is computed after the exact output mean.
Difference from B12: B12 trains the shared798 semantic branch on one OOF world
per fit row, serving averages three worlds. This proposal has 96 independent
physical HEAD coordinates, common held calibration, and final-average risk.
Seed changes construct fixed branches for the contrast; they are not a search
axis and no old failed configuration is promoted by seed selection.

Construction cost and concrete audited paths:

- Existing world0 complete19 can be reused after checksum/fit/shift verification.
- For each stage, two new19-member branches on identical A are needed. At
  selection+refit this is four branches, 76 Time-member fits (24 canonical6
  member fits plus52 rebuilt pool fits). Reuse the same A-only fixed baseline
  and its preprocessing/shift across branches to isolate Time teacher seeds;
  those sources already exclude C. If root instead requires different full
  canonical teacher baselines, add four V20Y/MDV2/upstream builds and update
  the scope/cost before execution. No numeric wall-time is claimed yet.
- New independent branch seed policy: fixed offsets on each member training
  seed, preserving recipe and archived epochs. Record both original member
  ordinal and actual training seed. Branch identity must include seed policy,
  A/C hashes and all source/weights hashes. Existing canonical cache identity
  lacks alternate seed support, so old cache routines cannot build these safely.
- Actual canonical6 member fit primitive is distribution._stage(expert_x,
  y_A,[1],recipe,seed,epochs=archived_epochs), as used by
  20261001_until20/parent_engine/canonical/canonical_parent.py:111.
- Pool primitive is distribution.fit_predict(recipe,X_A,y_A,X_A[:4],seed,
  feature_names), reading EXPORTED_CHECKPOINT, as used by
  20261001_until20/baseline_protocol.py:199. It selects its own stopping rows
  internally within A. Do not call baseline_protocol itself: its cache writes
  target the old research directory and its loader materializes broader y.
- Isolated future adapter must directly call source-bound primitives with
  selective A-only labels, direct outputs exclusively under service_objective,
  and serialize seed/epoch/internal stopping indices. It must not call legacy
  worker.run or canonical.build_parent. Implemented as teacher_adapter.py;
  two full-A members benchmarked, full76 awaits root source freeze.
- After branches exist, JVP extraction requires3*19*32 member directions for
  C and stage query, plus cold reconstruction. Fit96-variable joint LAD once,
  and three rank32 own LAD controls; no teacher duplication between arms.

Mechanical coverage implemented: three-branch common-exclusion validation,
exp(log member) physical JVP chain rule, exact96 committee design, identical
serving loss gradient and finite differences. Synthetic PASS does not establish
actual loader correctness, convergence, teacher construction or benefit.

Source status: IMPLEMENTED_PENDING_ROOT_SOURCE_FREEZE_AND_FULL76_CONSTRUCTION.

Actual benchmark: dev0 selection A=733, C=367. Canonical ordinal0 seed360927
205 archived epochs took4.956s; pool ordinal6 seed360975 selected285 A-internal
epochs, refitted full A, took11.066s. Both checkpoint recipes, A-only scalers,
saved prediction replay and fresh-process bitwise reconstruction passed. This
is primitive engineering evidence; complete committee graph replay and benefit
are still unestablished. Resource initial gate and actual dependency versions
are in BENCHMARK_RESOURCE_GATE.json and DEPENDENCIES.json.

Implemented exact solver convention: joint96 lambda_l2=.002; own each32
lambda_l2=.006. The inherited solver uses lambda/2, so these produce literal
.003/3 sum beta² for both joint-risk and averaged-own-risk. Synthetic converged
certificates agree with the independent torch objective, not just own loss.

Read new research_policy.py as finite evidence-gate controller; it is neither
a model-generated hypothesis source nor proof of research completion. Existing
worker_template learning_calls fit_predict ABI is retained; stage derives from
current-fit hash so the existing wrapper needs no extra stage field.
