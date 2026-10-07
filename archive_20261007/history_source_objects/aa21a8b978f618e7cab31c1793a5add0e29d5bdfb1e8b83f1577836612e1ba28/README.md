# Remote GPU research archive plan (post-deadline, not executed)

Source: `ubuntu@117.50.220.91:/home/ubuntu/ai_gt_gpu_20261003`
Destination: `D:\AI+钢铁4\ai_gt_gpu_20261003`
Deadline gate: do not run the copy before **2026-10-04 12:00 BJT (UTC+08:00)**. The plan captures a read-only remote snapshot now; the PowerShell runner refuses to execute early.

The remote root was reachable read-only and currently contains 4,038 files and approximately 1.6 GiB. No research process was observed at the snapshot check (the only matching process was the read-only SSH command itself). The copy is intentionally not started by this preparation task. The runner performs a preflight, records a remote metadata manifest and SHA-256 manifest, copies the complete root with `scp -r -p`, and verifies every local file against the pre-copy remote hashes. It refuses to overwrite an existing destination unless `-AllowExisting` is supplied. It never stops or kills a remote process and never deletes remote data.

Required retention anchors are explicitly checked and hashed:

- `noise_weighted_e235_v1/` (including `AUDIT.json`, `RESULT.json`, `run.py`, `run.log`, six weighted/unweighted checkpoints).
- `gami_pair_v2/P_deep/` (including `FREEZE.json`, `ADMISSION.json`, `runs/P/COMPLETED.json`, `EVENTS.jsonl`, `STATE.json`, and the 500-step fit/query/step checkpoints).
- `gami_pair_v2/C_deep/` (same completion and 500-step checkpoint set).

Files in this directory:

- `archive_gpu_research_after_1200.ps1`: gated transfer plus manifest/checksum verification runner; not invoked here.
- `REMOTE_SNAPSHOT_20261004.json`: read-only snapshot facts and critical hashes observed before transfer.
- `remote_file_metadata_20261004.tsv`: read-only remote file list with byte sizes and mtimes at preparation time.
- `critical_hashes_20261004.sha256`: read-only SHA-256 anchors for the required latest artifacts.

Execution order after the deadline: run the script from PowerShell, review its preflight output, allow the full copy to finish, then require `ARCHIVE_COPY_RESULT.json` with `hash_mismatches = 0` before treating the archive as verified. If the source changes during the copy, the hash comparison fails closed and the result must be retained for diagnosis; do not claim a verified archive.

After 12:00 BJT, run:

```powershell
& 'D:\AI+钢铁3\research\cross_project_diagnosis_20261004\archive_plan\archive_gpu_research_after_1200.ps1'
```

The dedicated SSH identity and pinned known-hosts file are read from the existing `C:\Users\huani\.ssh` paths; the runner does not change SSH credentials or purchase/renew the GPU rental.
