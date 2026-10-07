# Final-window correction record

UTC 2026-10-04 00:xx review corrected two material stale conclusions.

1. The dedicated GPU virtual environment `/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python` reports `torch 2.11.0+cu126` and `torch.cuda.is_available() == true`; the earlier system-Python probe (`/usr/bin/python3` without torch) was an environment limitation, not proof that CUDA/PyTorch was unavailable. Current `nvidia-smi` is 0% utilization, 4 MiB used, 49140 MiB total, and no matching research Python process is running.
2. The architecture line's learned_L500 strict OOF result is a fixed-genotype retrain comparison, not nested architecture-selection OOF: the learned genotype was selected from the original 1468-ID FIT packet, and held folds overlap it by 479/500/489 IDs. Held labels were excluded from the fixed-genotype retraining/evaluation packets, but the graph-selection stage had already seen them. Do not call this independent architecture-transfer evidence.
3. Parent-anchored operator residual evidence is cleaner because it does not reselect the graph per held fold, but its audited aggregate is negative (learned residual 96.3449757894 vs parent 96.3457474853, delta -0.0007716959); stop that family.
4. The local recovery archive at `D:\AI+钢铁3\research\cross_project_diagnosis_20261004\deadline_0900\closed_project.tar.gz` is being re-transferred from the dedicated recovery host because the earlier 507543552-byte copy was truncated. Remote authority is 660518311 bytes, SHA256 `1e525d61ec0c4cc602371ad7592ec84838f5838d8e467c534ac085f4f627ed30`.

No new training is admitted in this correction pass. This record is evidence cleanup and delivery integrity work.
