# V9 / V10 parallel-RSI candidates — 2026-09-23

Official best remains **V7A = 96.3936**. V9/V10 have no official score yet.

## V9
- Time = 25% V7A Time + 75% additive-kernel Time.
- Iron latent target: z = log(Iron) - 0.35 log(Time).
- Iron reconstruction uses the NEW blended Time.
- Final Iron = 50% V7A Iron + 50% reconstructed latent Iron.
- Frozen evidence: seeds 2026092385 / 86 / 87 all 5/5 positive.
  - mean gains: +0.033838 / +0.045625 / +0.041001
  - min gains: +0.010691 / +0.014109 / +0.007939

## V10 — preferred unscored candidate
- Same Time branch as V9.
- Two additive latent lineages c=.35 and c=.50.
- Both reconstruct Iron with the new blended Time.
- Geometric mean of the reconstructed Iron branches.
- Final Iron = 50% V7A Iron + 50% latent-family geometric mean.
- Frozen later audits:
  - seed 2026092388: 5/5 positive; mean +0.051483; min +0.038083
  - seed 2026092389: 5/5 positive; mean +0.054264; min +0.021171
  - seed 2026092390: 5/5 positive; mean +0.050212; min +0.003780

All folds reuse the historically exposed 2754 training rows. These are stability checks, not independent hidden-test evidence.

V11 (c={.20,.35,.50}, 65% latent) stayed positive but did not consistently beat V10 on a later audit and is pruned.

Reproduce V10 with code/deploy.py. Exact artifact hashes are in STATUS.json.

## 2026-09-24 V10 artifact repair

A repository integrity bug was found in `V10/submission.zip.b64`: the text file had the right length/head/tail but differed in its middle bytes from the locally verified submission archive, so decoding produced a corrupt ZIP and did not match the declared SHA-256.

Repair:
- restored `V10/submission.zip.b64` from the verified local `submission.zip`;
- repaired base64 Git blob SHA: `9032d382963e913793442f5391fc230fea9cd8e0`;
- added the actual binary `V10/submission.zip` to GitHub;
- binary Git blob SHA: `fb8692ddbe7ccff1ce37b81789b840e5f26b7cce`;
- binary ZIP SHA-256 remains `72da38b63eda4092fe59e2da6596338c16d7b124d2630c303efab11302615246`;
- local `unzip -t` reports no errors.

This repair changes only artifact preservation; it does not change any V10 predictions, model recipe, or candidate status.
