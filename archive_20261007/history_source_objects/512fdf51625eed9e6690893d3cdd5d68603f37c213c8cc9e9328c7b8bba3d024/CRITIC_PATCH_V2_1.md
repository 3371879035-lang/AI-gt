# V2.1 critic correction after observed search collapse

The frozen round-01 job list selected **five local-ridge jobs out of six**.
Those jobs were actually executed and are preserved; they are not rewritten as
if the corrected policy had selected them. The original engine source is
archived under `runs/cpu_v2_01/source_versions/a67280e30983c2a9/`.

The failure was at the search level: a novel-family Boolean ranked ahead of
retrospective replay merit and the exact agent-authored proposals. Most islands
therefore converged onto the same previously untried family. Generating 4096
programs did not, by itself, guarantee six distinct experimental directions.

The v2.1 engine changes the *next* round, after receiving these observations:

- At most two jobs from the same learner family in a batch.
- Family-cap matching looks ahead to the restricted history-teacher island;
  earlier slots cannot consume both residual-MLP slots and silently drop that
  island. Every island remains represented when a feasible assignment exists.
- Two exact agent-authored recipes receive reserved trials when at least two
  admissible, nonduplicate founders can fit the batch. The other slots still
  consume replay-directed evolved programs. The records identify which slots
  were reserved; this is not presented as all trials being replay-optimal.
- Valid `desired_parent_id` references are honored, and proposal evidence node
  IDs remain separate from the executed lineage parent.
- A protected mutated child continues its learner with an actual training
  change. Changing only mixture weight or target mapping does not increase
  protected lineage depth.
- Larger attention recipes are deferred when outside the currently profiled
  CPU tier, or when an available same-architecture cost estimate exceeds the
  current three-fold budget. They retain unknown outcomes; deferral is not a
  claim of poor accuracy or a categorical prohibition on GPU experiments.
- Nondefault learning-rate and batch-size overrides are rejected by this
  bounded grammar rather than silently discarded. Unsupported teacher kinds
  are rejected as well.

The regression suite contains explicit tests for the six-island capacity
assignment, two exact feedback trials, desired-parent identity, substantive
depth accounting, and high-cost deferral. All 18 engine tests passed before
handing the new source to the main runner for its next frozen version.

This is a recorded agent-led correction to the exploration algorithm after
real results. It does not retroactively prove that the corrected controller
improves competition score, nor does the initial-batch pilot establish the
advantage of a recursive controller.
