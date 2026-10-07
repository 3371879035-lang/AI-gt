# V19 read-only audit: V18 feedback contract

Status: **REJECT_CURRENT_V18_FEEDBACK_CLAIM**

No V18/proto source was modified and no run was launched.

## Findings
### F1 BLOCKER — No feedback-driven next action
Rows are measured and recorded, but no learned/replay policy updates the next batch. The claimed all-history Dream feedback loop is absent; later segments are predetermined.
Evidence:
- runner.py:9 fixed SPECS is a 24-item Cartesian menu
- runner.py:60 ids=range(seg*3,...) selects by segment index
- runner.py:67 best=max(history,...) only writes metadata
- runner.py:68 final best does not alter later ids or specs

### F2 BLOCKER — WMAPE parent denominator is wrong
Both should use the fixed true-target denominator abs(y[ho]).sum(0). Current parent-vs-candidate gain is not the official WMAPE delta and can change ranking. Capsule audit measured denominator ratio parent/true from 0.9941 to 1.0030 across worlds/folds.
Evidence:
- runner.py:10 wmape(a,b) divides by abs(a).sum(0)
- runner.py:55 computes wmape(P[ho], y[ho]) for parent and wmape(pred,y[ho]) for candidate

### F3 HIGH — parent_fit_oof is not proven OOF
The stored parent predictions are in-sample predictions of the selection model on a, not an independently reconstructed OOF parent for each V18 hold fold. This is legal fit-only data in the broad sense, but it invalidates calling it OOF and can make fold gains optimistic. Rebuild parent predictions per V18 fold from fold-train rows or freeze the baseline as explicitly full-fit and do not call the result OOF.
Evidence:
- build_caps.py:20 copies p[pa] into parent_fit_oof
- PARENT_BUILDER_SNAPSHOT.py:179 defines pa=sel[train_prediction]
- PARENT_BUILDER_SNAPSHOT.py:153-156 trains selection model on a and evaluates selection_y on b
- PARENT_BUILDER_SNAPSHOT.py:179 returns train_prediction on the same a rows

### F4 HIGH — Checkpoint restore evidence incomplete
A checkpoint exists, but true restore reproducibility is not demonstrated. Add a fresh process restore test with prediction hash, optimizer state hash, Python RNG, NumPy RNG, Torch CPU/CUDA RNG.
Evidence:
- runner.py:55 saves model/optimizer/alpha/mask/stats/seed/rng_torch/rng_numpy but no restore-and-compare check and no Python/CUDA RNG state

### F5 MEDIUM — Architecture search is finite menu, not learned structure
The projection model has a learned gate inside each trial, but the search controller does not learn which raw-feature topology to propose next. This is a model-side gate experiment, not a Dream-RSI replay controller.
Evidence:
- runner.py:9 SPECS enumerates channels/top_k/head_width/split only
- runner.py:30-53 model alpha starts zeros and is trained, but no candidate alpha policy/action state reaches next segment

## Capsule status
All three capsules are raw 22-feature, fit-label-only and contain no query labels. This passes the data-presence gate but cannot override the feedback and denominator blockers.

## Repair gate
- Replace wmape(parent,y) with one shared true-target denominator per fold for parent and candidate.
- Build fold-specific parent_fit_oof from parent training only on fold_train_i, or mark baseline full-fit and do not use it as OOF evidence.
- Implement replay controller that observes every completed candidate row, updates state, and derives next candidate topology/alpha from recorded history; preserve previous policy as a measured candidate.
- Add fresh-process checkpoint restore hash checks before any scientific interpretation.

## Primary sources
- Dream-RSI: https://arxiv.org/abs/2609.14858
- DeepSeekMath / GRPO: https://arxiv.org/abs/2402.03300

These sources were consulted for protocol semantics only; no external weights or data were used.
### F6 HIGH — Admission metadata stale
`ADMISSION_V18.json` says `ADMITTED_FOR_CLOUD_RUN` while `cloud_started` is false, and its recorded runner/static hashes differ from the files audited here. Recompute admission after freezing one runner; hash equality is a launch gate.
