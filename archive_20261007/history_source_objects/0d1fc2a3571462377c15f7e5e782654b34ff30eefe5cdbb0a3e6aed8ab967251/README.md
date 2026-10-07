# dual_tree_interaction_v1

New method family: two independent ExtraTrees regressors learn fit-only log residuals
to the recorded parent, with explicit pressure/temperature/flow interactions and
parent features. It is separate from projection, GRPO, and Dream lines.

Run `D:\python\python.exe -X utf8 -B static_audit.py` for the static gate. A one-fold
diagnostic is `... train.py --dev 0 --fold 0 --out runs/dev0_fold0 --trees 120 --score`.
The hold score is `LOCAL_ONLY`: the current parent capsule is non-nested, so this
branch cannot be called a submission until fold-specific parent OOF is rebuilt.
The trainer does not read hold labels; scoring reads them only after training.
