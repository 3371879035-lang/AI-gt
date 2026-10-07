# Model-driven Dream / GRPO closed loop v1

This is a new, typed structural search line. It is not a parameter sweep and
does not reuse the old shared/split/trunk grammar. A policy samples a typed
two-view process model (material/energy view and pressure/thermal view), with
fusion chosen from concatenation, FiLM cross-view modulation, and low-rank
bilinear coupling. The model is trained from scratch for the two targets.

Each segment performs four train-only trials. The policy receives group-relative
dual-target rewards and updates its logits with the saved old log probabilities,
clipping, KL regularisation, and an explicit novelty term. A feedback controller
then records one of `deepen`, `continue`, `branch`, or `stop`; that decision is
used to set the next segment's temperature, forbidden grammar values, and update
budget. Four failed segments stop the line. No test labels, official scores,
historical test predictions, external data, or pretrained weights enter any
reward, model, checkpoint choice, or calibration.

The script only performs a train-only search and a later sealed outer check. It
does not create a submission ZIP. The W07 files are used only as a research
comparison capsule after a candidate is frozen; this is not an official-score
claim. The current grammar has 3x3x3x3x3 = 243 typed proposals.

Production CPU layout is 10 worker processes x 2 torch threads (20 threads).
Use `--smoke` for a short one-segment implementation check.
