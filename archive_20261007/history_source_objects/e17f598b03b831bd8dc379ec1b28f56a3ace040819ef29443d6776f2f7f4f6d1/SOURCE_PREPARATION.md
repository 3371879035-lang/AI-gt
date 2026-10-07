This is an engineering repair for the never-started transitions arm of the original dev0 pair. It is SOURCE ONLY. No actual execution, numerical imports, fits, data/model loading, process mutation, supervision changes or Git operations were performed during preparation.

Read directly: original actual_engineering/run.py, unchanged main.py, PROPOSAL.json, worker_template.learning_calls, FUNCTION_TRAIN_ACTUAL_FAILURE_DIAGNOSIS.json, FUNCTION_TRAIN_COLD_RECOVERY_ROOT_GATE.json, cold_evidence_recovery/run.py and its REPORT.json.

The original diagonal already consumed selection 202 and ownrefit 122 optimizer epochs, two fits and 50 origin solves. Its selected fresh inference was subsequently recovered with zero fits. Its refit and terminal models were never saved and cannot be recreated as evidence without another fit; this helper does not authorize any diagonal repetition or pretend the pair is complete.

Changes from the original helper:

- One allowed arm: transitions. The paired launcher and its four-fit/pair aggregation path are removed.
- A new independent exact root gate binds this helper, protocol, manifest and AST report. Original main, proposal, source set and all input bytes remain bound unchanged. Both before and after execution are checked. Root must personally read the entire helper and protocol and independently freeze the exact hashes before any actual authorization.
- Each process loads unchanged main.py first, so its original 5.9 GiB admission occurs before numpy/torch imports. Helper references the already cached numerical modules afterward.
- Selection immediately saves selected and terminal learned models before attempting the ownrefit. Each returned model's curves, fit state, fit/query indices, target-free X/parent input and expected predictions are preserved. Ownrefit saves its own model immediately on return. All three bundles precede every cold child. No model overwrite is used by subsequent postfit diagnostics.
- Every cold child is inference only, accepts exact X/parent keys, checks the same source/input hashes, and leaves one-shot receipts. Failure leaves partial evidence, START and ERROR in the independent new directory. There is no retry or removal of original START.
- The unchanged scientific callback retains 5 GiB runtime reserve, native1 and periodic observed total CPU cap20. Admission retains 5.9 GiB, exactly22 logical cores and idle>=3. These are measured admission/periodic checks; no continuous OS-wide CPU enforcement is claimed.
- Labels are read exclusively via the original selective teacher adapter for tr; outer labels remain NaN and no outer scoring is included. The fixed original worker supplies selection then ownrefit with its selected exact epoch count.

Remaining real fit budget is transitions selection→ownrefit: two fits, maximum800 optimizer epochs, 50 origin solves consisting of48 IRLS and2 ridge initializations; seed2026100301, max_epochs400, patience80 and1800 seconds per fit remain unchanged. No fit is currently authorized by these preparation files.

Read-only process evidence at2026-10-03 20:21:28+08:00 records original PRIVATE/transitions directory and START absent, and no matching Python process. This is a time-stamped observation, not a perpetual guarantee. A future root admission should recheck process state without modifying other processes.

AST_REPORT.json was produced with Python stdlib ast/hashlib/json/pathlib only. It parses the source, records source and AST hashes and checks the restricted arm/no paired launcher, main-before-numeric order, all-evidence-before-cold ordering and absence of process termination. No numerical code was executed. SOURCE_MANIFEST.json also binds this read-only process snapshot and the diagnosis/recovery evidence.

Even a successful transitions report stays LOCAL ONLY with paired_complete=false, benefit_established=false and candidate=false because diagonal refit/terminal evidence is unavailable. An incomplete pair is not negative scientific feedback and does not create a new hypothesis.
