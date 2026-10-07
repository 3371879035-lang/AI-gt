# E235 strong-source audit (read-only, 2026-10-05)

## Finding

E235 has an exact verified time incumbent and an iron parent, but no single saved same-fold dual-target E235 checkpoint. Any new dual-target line must rebuild the iron V20Y model fit-only in each development fold and pair it with the time warm-expert bank. The full deployment V20Y joblib must not be used as an OOF teacher.

## Iron source

- Source: `D:\AI+钢铁2\research\20261002_until22\user_requested_E235\MODEL_REPRODUCTION\t2\source\work\v20y_final_20260926\v20y_model.py` plus `core.py`, `additive.py`, `v16_pipeline.py`, `v17_pipeline.py`.
- `v20y_model.py` SHA256: `4a8d4a5b00c2bf769ffa34a0efbef50e8363d9a4b81100571ba259779ad784d8`.
- Deployment model: `...\t2\models\v20y.joblib`, SHA256 `a7ae79f6ef41ef3aca720447799312a8157f4c9caa238c5e3c0a0529a4fc4978`; this is full-data deployment and is not a fold-local OOF teacher.
- Legal fold use: call `V20Y().fit(data.iloc[fit_idx])` separately for each fold; do not load the full joblib in an inner/outer evaluation.

## Time source

- 13 fit-local warm experts per fold, `cols: [1]`, `target_scope: time`.
- Source: `D:\AI+钢铁2\research\20261002_until22\data\warm_experts\source\distribution.py`, SHA256 `24742f66dd3e40fe85d28218e8062f55a86b74c9501bc0602247bec6cdbf6f49`.
- Warm SAM source SHA256: `19c608ff0c59b37bfb9b52ec1b489c88b17060cd368c20f1235fb8bdcc6df54d`.
- Dataset SHA256: `bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841`; seed `261002`; max epochs `80`; learning rate `0.0003`; sharp radius `0.05`; selected epochs dev0/dev1/dev2 = `1/16/11`.
- Saved E235 model hashes: dev0 `d1ec1b5cff2cf556faac58ebf33a729d2c74686f7c9932479757cf8130491fba`; dev1 `416c8cf7843446b1b6d4dc85184448ddfea22065566faeceb7baed6fa8c787b7`; dev2 `506e6cba7d50cfd386601fdfd15425368e48db2ec9c4c061f9aab5c0efdfaf12`.

## Yardstick and proposed lawful next line

- Yardstick: `D:\AI+钢铁1\HANDOVER_SUBMIT\02_code_materials\E235_DEV_YARDSTICK\E235_dev{0,1,2}.npz`; README states these are the true E235 3-fold incumbent predictions (689/688/688). The iron column is byte-identical to the parent in all three saved folds; E235 gains are time-only.
- New line: reconstruct V20Y fit-only per fold; freeze the 13-expert time bank and its E235 warm-SAM state; train one supervised joint gate or shared representation with iron/time outputs; compare against exact E235 with the same folds and no test labels/official feedback. This is a genuinely new equation only if the joint gate changes both targets; it is not another residual coefficient sweep.

## Status

Read-only audit only. No old files changed, no training run started, no ZIP produced, and no official score claimed.
