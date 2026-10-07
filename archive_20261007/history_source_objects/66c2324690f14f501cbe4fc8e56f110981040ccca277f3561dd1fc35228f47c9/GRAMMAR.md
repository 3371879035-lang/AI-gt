# GRPO structural graph grammar (proposal only)

`predictor.py` defines a finite categorical generator over two path choices and
the official 21 continuous input fields. A generated graph chooses either a
single shared 21→20→20 trunk followed by two target heads or two target-specific
21→20→20→1 paths. It also chooses one unordered cross-feature pair for iron and
one for time from the fixed 210-pair universe; shared graphs add one additional
pair interaction consumed by both targets. Pair operators are always the same
2→20→20→1 ReLU MLP. The generator changes topology and pair identity; it does
not vary seeds, optimizer rates, hidden widths, or operator families.

`fit_from_scratch` creates a new dual-target positive log-link model for every
frozen graph and trains its weights from zero-head initialization. It never
loads W07, V20Y, NAS, or any other trained parameters. `grpo_search` is the
bounded policy update callable: it samples a group of graph categories, trains
each graph on FIT-A, scores the sealed predictions on FIT-B, normalizes rewards
within the group, and applies one fixed Adam update to categorical logits.

The module has no executable training path. `ROOT_GATE_REQUIRED.json` is
explicitly pending, so a later runner must first create a separately audited
approval binding source hashes, exact FIT capsules/fold, and the absence of
query/outer labels from workers. No ZIP or official score is produced here.
