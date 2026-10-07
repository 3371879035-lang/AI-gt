# Strict parent OOF rebuild v1

`rebuild_oof.py` is an adapter around the sealed `warm_sharpness.py` API. It
maps each V18 local fold index through the parent capsule's global `a` row IDs,
then checks a fold-specific `warm_experts` manifest before allowing a rebuild.
The check is fail-closed: the current manifests are full selection/refit
partitions, so they are rejected and no prediction is produced.

Current check:

```text
D:\python\python.exe -X utf8 -B rebuild_oof.py --dev 0 --fold 0
```

This reports `BLOCKED_NO_FOLD_SPECIFIC_WARM_MANIFEST` because the current refit
manifest has 1,376 fit rows while V18 fold 0 requires 733 train rows. The
adapter does not relabel the full-fit parent as OOF. Once independent
fold-specific expert manifests exist, run with `--run`; the script still passes
only fold-train labels to `warm.fit_predict`, uses fixed settings, and writes a
prediction NPZ plus a JSON provenance record. It never reads query labels.
