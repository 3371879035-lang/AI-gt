# V17 AI handoff

If you are another AI taking over this competition, treat the following as authoritative:

1. `/CURRENT_BEST.json`
2. `/COMPETITION_STATE.md`
3. this V17 `final_repro/README.md`
4. `/SUBMISSION_LEDGER.csv`
5. `/releases/DREAMRSI_INDEX.md`

Current official best:
- V17 bagged joint latent
- score 96.4662
- Iron WMAPE 0.035305
- Time WMAPE 0.035371

Do not infer the current champion from old chat messages or stale experiment reports.

V17 is V16 plus one Iron-only low-radius branch:
- 32 bootstrap V15-style joint IMQ models
- 80% row sample, replacement
- seed 891
- geometric aggregation
- c=0.35 latent reconstruction using V16 Time
- 50% blend with V16 Iron
- Time unchanged

The exact submitted ZIP is stored as `submission.zip.b64`.
The GitHub Actions cold-start reproduction run `36026469149` succeeded and uploaded a fitted model artifact.

For new research, keep V17 frozen and create a new version directory. Use V17 as a preferred Dream-RSI replay parent, but preserve V16 as its parent and negative/positive lineage evidence.
