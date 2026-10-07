# Recovery/archive integrity audit

- Audit time (UTC): 2026-10-04T01:03:46.373174+00:00
- Scope: read-only local inspection under `D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1`; no training or network transfer.
- Scientific re-audit: **not performed**. This records archive integrity and resumability evidence only.

## Immediate finding

`session_recovery/closed_project.tar.gz` is **TRUNCATED**: actual size `507,543,552` bytes vs LATEST expected `660,518,311` (delta `-152,974,759` bytes). Actual SHA256 `68230c2c5d3f1903df7a8585ceabb8f91a28266ebe2dfb87df09b5e1227bfbe8` does not match expected `1e525d61ec0c4cc602371ad7592ec84838f5838d8e467c534ac085f4f627ed30`. Tar streaming stopped with `ReadError: unexpected end of data` after 2,118 members; last member reached was `warm_adaptation_engineering_root_v1/FIT_inputs/repeat_f2_inner__identity_ssl_frozen/PARENT.pt`. Treat it as unusable until re-transferred and verified.

## Archive inventory

| Archive | Size | SHA256 (prefix) | Tar | Sampled resumable state | Source package | Assessment |
|---|---:|---|---|---|---|---|
| `architecture_learning/hard_private_payload.tar.gz` | 80,408 | `f06e7c48972a720f…` | PASS | no | no | Contains hard graph/freezes and QUERY_FEATURES packet, but no source package or resumable checkpoint/optimizer/RNG. |
| `architecture_learning/observations/1791054443569298000_results.tar.gz` | 11,956,027 | `19f31fd594904784…` | PASS | yes | no | Contains sampled resumable checkpoint with model, optimizer state, RNG and sampler/row-generator state; archive has no complete source package and must be paired with the corresponding private_payload/source archive. |
| `architecture_learning/observations/1791055001971892300_results.tar.gz` | 52,841,860 | `eccc24b4dcdc7666…` | PASS | yes | no | Contains sampled resumable checkpoint with model, optimizer state, RNG and sampler/row-generator state; archive has no complete source package and must be paired with the corresponding private_payload/source archive. |
| `architecture_learning/observations/1791056756940528900_results.tar.gz` | 22,577,152 | `7e808a2199148d67…` | TRUNCATED | yes | no | Archive is truncated/unusable as a complete recovery artifact; sampled earlier checkpoints may contain optimizer/RNG, but the archive cannot be accepted until re-transferred and re-hashed. |
| `architecture_learning/observations/1791056919095881800_continuation.tar.gz` | 7,012,352 | `d5cc0785893f469d…` | TRUNCATED | yes | no | Archive is truncated/unusable as a complete recovery artifact; sampled earlier checkpoints may contain optimizer/RNG, but the archive cannot be accepted until re-transferred and re-hashed. |
| `architecture_learning/observations/1791058933535157600_results.tar.gz` | 733,080 | `f0f1861d3ae4e7e9…` | PASS | yes | no | Contains sampled resumable checkpoint with model, optimizer state, RNG and sampler/row-generator state; archive has no complete source package and must be paired with the corresponding private_payload/source archive. |
| `architecture_learning/observations/1791059080110803400_results.tar.gz` | 4,305,314 | `52196b175720fdb7…` | PASS | yes | no | Contains sampled resumable checkpoint with model, optimizer state, RNG and sampler/row-generator state; archive has no complete source package and must be paired with the corresponding private_payload/source archive. |
| `architecture_learning/observations/1791059097789732300_results.tar.gz` | 4,305,314 | `582e710532982d27…` | PASS | yes | no | Contains sampled resumable checkpoint with model, optimizer state, RNG and sampler/row-generator state; archive has no complete source package and must be paired with the corresponding private_payload/source archive. |
| `architecture_learning/observations/new_continue_v1.tar.gz` | 28,363,223 | `f13404dc9584508b…` | PASS | yes | no | Contains continuation source/metadata and sampled complete NAS checkpoints, but no full base source package; pair with architecture_learning/private_payload.tar.gz. |
| `architecture_learning/private_payload.tar.gz` | 272,661 | `79a84119a9a2cd54…` | PASS | no | yes | Contains source package and FIT/feature packet(s), but no resumable training checkpoint with optimizer/RNG. |
| `continuation/results.tar.gz` | 1,518,847 | `e2b0e27643ae90fd…` | PASS | yes | no | Contains sampled resumable checkpoint with model, optimizer state, RNG and sampler/row-generator state; archive has no complete source package and must be paired with the corresponding private_payload/source archive. |
| `log_coordinate/results.tar.gz` | 1,870,050 | `5e36aa8b458f890e…` | PASS | yes | no | Contains sampled resumable checkpoint with model, optimizer state, RNG and sampler/row-generator state; archive has no complete source package and must be paired with the corresponding private_payload/source archive. |
| `private_payload.tar.gz` | 313,370 | `c7aea6166acd447b…` | PASS | no | yes | Contains source package and FIT/feature packet(s), but no resumable training checkpoint with optimizer/RNG. |
| `results.tar.gz` | 1,865,648 | `3b91a79d6d4e7e0c…` | PASS | yes | no | Contains sampled resumable checkpoint with model, optimizer state, RNG and sampler/row-generator state; archive has no complete source package and must be paired with the corresponding private_payload/source archive. |
| `session_recovery/closed_project.tar.gz` | 507,543,552 | `68230c2c5d3f1903…` | TRUNCATED | no | no | Archive is truncated/unusable as a complete recovery artifact; sampled earlier checkpoints may contain optimizer/RNG, but the archive cannot be accepted until re-transferred and re-hashed. |

## Interpretation

- The NAS source payload (`architecture_learning/private_payload.tar.gz`) and the operator source payload (`private_payload.tar.gz`) are source/data packets; neither is a resumable training archive because no optimizer/RNG state is present in the payload itself.
- Valid architecture/operator result archives contain checkpoint objects whose nested state keys include model plus optimizer(s), RNG, and sampler/row-generator state. They are resumable state evidence, but result archives do not carry the full source package; pair them with the matching source payload and freeze/recipe metadata.
- `architecture_learning/observations/1791056756940528900_results.tar.gz`, `1791056919095881800_continuation.tar.gz`, and `session_recovery/closed_project.tar.gz` fail tar streaming with unexpected end of data. Their earlier members may be readable, but they are not complete recovery artifacts.
- `hard_private_payload.tar.gz` contains hard graph/freezes and `QUERY_FEATURES.pt`, not model/source/optimizer/RNG state.
- Archive integrity is separate from a scientific re-audit; no claim about model quality or official score is made.

## Output

Full machine-readable evidence: `D:\AI+钢铁3\research\cross_project_diagnosis_20261004\deadline_0900\RECOVERY_AUDIT.json`
