# Controller first-batch pilot

This pilot compares the **same six candidate / three development-fold budget**
for the main first batch, fixed agent founders, and a frozen hash-based
round-robin choice. The first two policies coincide because round zero has no
trusted replay outcomes. Their identical results are a control, not evidence
of improvement. This pilot cannot establish recursive search superiority.

The shared allowed space is the original 4096-program population with a CPU
tier applied without using model outcomes: attention requires standard inputs,
width 64, depth 0 and at most 240 epochs; other neural learners permit width up
to 128, depth up to 1 and at most 240 epochs. All original non-neural recipes
remain allowed. Every main candidate must belong to this space. The exact
allowed fingerprints, source/data hashes, seeds and row folds are frozen in
`controller_pilot_v21/PROTOCOL.json` before execution. The earlier
`controller_pilot/PROTOCOL.json` is retained as an **unexecuted** initial plan.

Round robin selects one nonfounder per island using a fixed SHA-256 ordering.
It does not read result records when choosing jobs. The fixed baseline reuses
main results only after the benchmark validates recipe, seed, data, fold
contract and prediction hashes. The fixed records retain their original full
source hashes; the new controls record the v2.1 source hashes. Reuse requires
byte-identical `learners.py` and every champion numerical module. The independent
read-only AST review in `REVIEW_CONTROL_SOURCE.md` additionally verifies that
prediction mapping, score deltas, baseline fitting and the learner invocation
did not change. The full source trees are **not** claimed identical. Reused candidate-fold evaluations are
reported separately from new work. Different learner component fits and CPU
times are measured, **not described as equal**. Failed partial fits may be
underrepresented by completed-fold fit counters; the report explicitly says so.

Freeze the protocol, without training:

```powershell
python work/massdream_rrsi_v2_20260926/evaluation/benchmark.py --out work/massdream_rrsi_v2_20260926/runs/cpu_v2_01
```

Execute the frozen pilot after the first main batch finishes:

```powershell
python work/massdream_rrsi_v2_20260926/evaluation/benchmark.py --out work/massdream_rrsi_v2_20260926/runs/cpu_v2_01 --workers 3 --execute
```

`--count 3` is an optional smaller budget that must be chosen before freezing;
all three controllers then use only the same first three islands. The default
is six. Confirmation rows, competition test labels and official feedback are
not used. The comparison is descriptive on development data already exposed
to earlier research and must not be reported as an independent generalization
estimate or as proof that the full Dream-RSI/RRSI loop beats fixed search.
