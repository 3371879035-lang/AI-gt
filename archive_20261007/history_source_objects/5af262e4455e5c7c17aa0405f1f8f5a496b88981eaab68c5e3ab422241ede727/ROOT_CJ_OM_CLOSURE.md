# CJ-OM strict K=4 closure

- Status: **completed, negative, stop; no candidate ZIP**.
- Completed at: `2026-10-03T23:29:12.814862+00:00` UTC.
- Freeze: `69b05bedbfdd083a51b1c7a286663519a60b03288d063520f221a3b56a5ca0a1`
- Runner: `0f49ce6d30ca8381089697d8a10efd9bb18270eeea6c0a3bddcbb66344bb20a1`
- Package ZIP (research artifact only): `e4d3205c02344c07f2faca6ea565529b3f6774cf82f95f6e9f70cb5a4512ba83`
- Source/data/protocol: `24742f66dd3e40fe85d28218e8062f55a86b74c9501bc0602247bec6cdbf6f49` / `bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841` / `f95e0375746ebe7ab5c9f0f6e8837eafcadb4bad50f272b4ee31bba1a7227abd`

## Execution integrity

The strict K=4 plan produced 156 OOF jobs plus 39 fixed refit jobs = **195/195 jobs**, each with one `.npz`, `.pt`, and metadata `.json` (585 job files total). No in-sample fallback was used, and test inputs, test labels, official feedback, and outer labels were excluded from fitting.

A duplicate local launch was detected. Session `30766` was interrupted; session `2196` was retained. The final process check observed one remaining runner (`PID 43876`), and the deterministic tasks wrote the frozen paths. This duplicate is recorded for provenance; it does not authorize treating this run as an official candidate.

The remote RTX 4090 precheck was a no-go because `/usr/bin/python3` had no `torch` (`ModuleNotFoundError`). No remote jobs started. The separate precheck record is [`FAILED_PRECHECK.json`](./run_if_gated/FAILED_PRECHECK.json), SHA `6c260646120b5ee8644929d049bfc4c1efff3be18ac521260ff450355d5ff475`.

## Fold results (Time WMAPE; lower is better)

| fold | parent | equal | CJ | CJ-OM | CJ-OM minus parent |
|---|---:|---:|---:|---:|---:|
| dev0 | 0.037413271736 | 0.037782539721 | 0.037785480705 | 0.037998184284 | -0.000584912548 |
| dev1 | 0.035544452533 | 0.035507402504 | 0.035520645269 | 0.036006687444 | -0.000462234911 |
| dev2 | 0.036682430623 | 0.036740489112 | 0.036721182226 | 0.036636786065 | +0.000045644558 |

Mean CJ-OM delta versus parent: **-0.000333834300**. Only 1/3 folds improved; the required >=2/3 and +0.000128 gain gate failed. Dev0 and dev1 degraded materially; dev2 improved only +0.000045644558.

Decision: stop this mechanism, emit no ZIP, and do not spend an official submission on it. The full machine-readable closure is [`ROOT_CJ_OM_CLOSURE.json`](./ROOT_CJ_OM_CLOSURE.json), SHA `138fcf71d2d66e1255372a99936eec37866ae8d6134c25b4b7ae740aec2fa463`.
