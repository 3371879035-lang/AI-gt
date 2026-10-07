# Strict projection V18

V18 is a genuinely new structure line over all 22 raw input columns.  A
continuous supernet learns a 22 x 12 gated projection, then hardens the graph
to the top four links per latent channel.  Supernet weights are discarded and
the hard graph is trained from a fresh initialization.  The last residual head
is zero initialized, so the untrained model is exactly the frozen parent.

Each candidate is evaluated on three fit-only folds using target-normalized
two-output WMAPE and a parent-relative gain.  A segment measures a batch of
ten candidates; **all ten rows** are appended to `controller_state.json` and
used by the pairwise replay ranker.  The next segment mutates measured elite
masks only.  Selection is restricted to measured candidates, so no unknown
query or outer outcome is fabricated.  Each candidate/fold has its own
checkpoint, optimizer state, RNG state, hard mask and restore check; segment
directories are never overwritten.

Run the static audit first:

```text
D:\python\python.exe -X utf8 -B static_audit_v18.py
```

Local configuration is ten workers with two torch threads each (20 CPU
threads).  A future cloud launcher may use at most eight workers x two
threads, but this package does not upload or start cloud work.  A capsule is
accepted only when it has the exact fields in `CAPSULE_CONTRACT_V18.json`,
22 raw features, and no query/outer labels.  This is a bounded learned
structure/replay experiment, not a claim of unrestricted Dream-RSI.
