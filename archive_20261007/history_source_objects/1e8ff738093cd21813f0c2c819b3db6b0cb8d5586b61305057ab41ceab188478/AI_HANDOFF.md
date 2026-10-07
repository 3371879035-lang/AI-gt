# V16 handoff for another AI or reviewer

Start here. Do not infer the current version from old chat logs.

## Canonical state

- Repository: `3371879035-lang/AI-gt`
- Current best pointer: `CURRENT_BEST.json`
- Current official best: **V16 pressure cross-target**
- Official score: **96.4618**
- Iron WMAPE: `0.035393`
- Time WMAPE: `0.035371`
- Canonical reproduction directory: `work/v16_pressure_cross_target_20260924/final_repro/`

## What to read

1. `CURRENT_BEST.json`
2. `work/v16_pressure_cross_target_20260924/REPORT.md`
3. this directory's `README.md`
4. `AUDIT_REPORT.json`
5. `MODEL_MANIFEST.json`

## Reproduce from official V2 data

```bash
cd work/v16_pressure_cross_target_20260924/final_repro
pip install -r requirements.txt
python train.py --data-dir ../../round2_v2_20260922_96.2534/data --model-dir models_retrained
python predict.py --data-dir ../../round2_v2_20260922_96.2534/data --model-dir models_retrained --output reproduced_result.csv
python verify.py --generated reproduced_result.csv
```

Expected canonical 8-decimal digest:

`721376575c4b1d2771317046614295f60df0afc6a0ad33b86fb6b32136056459`

## Independent repository audit

GitHub Actions workflow:
`.github/workflows/v16-repro.yml`

Recorded successful run:
- run id: `35991764215`
- result: **success**
- all steps including cold-start train, prediction, canonical verification, and artifact upload succeeded.

Produced artifact:
- `V16-code-model-reproduction`
- artifact id: `10804094290`
- size: 4,189,544 bytes
- digest: `sha256:aa7dfcf2576122de79ca94e8de38101053fca32815713736e728e898328bc111`

The artifact contains the freshly fitted model and reproduced prediction. It is an independent output of the repository cold-start workflow, not the model copied from the chat session.

## Important historical correction

Do not reintroduce the old V15 reproduction error. V15's IMQ centers are generated from quantiles **0.04 through 0.96**, not 0.05 through 0.95.

## Editing rule

V16 is frozen. Do not modify files in its canonical directory when experimenting. Create a new version/experiment directory. Only update `CURRENT_BEST.json` after a higher official score is returned by the platform.
