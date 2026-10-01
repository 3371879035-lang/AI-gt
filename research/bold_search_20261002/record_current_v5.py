"""Bind current actual evidence, including the absence of a stronger local control."""
from datetime import datetime
from common import ROOT, read, write
stage=ROOT/'structured_residual_v5'
write(ROOT/'CURRENT_PHASE.json',dict(phase=str(stage),controller=str(stage/'controller.py'),
    driver=read(stage/'DRIVER.json'),status='completed_normal_review_in_progress',
    actual_completed_jobs=184,counts_include_controls_and_refits=True,
    current_stage_counts=dict(inner=30,unique_outer=12,failures=0),
    aggregates=read(stage/'REPORT.json')['aggregates'],
    next_preparation='score_partition_v6: honest per-tree L1-score partition supervision; not yet frozen or trained',
    updated=datetime.now().astimezone().isoformat()))
write(ROOT/'C063_CONTROL_AVAILABILITY.json',dict(
    scope='Read-only research plus user-provided immutable Desktop artifact; no Steel1/2 access',
    user_official_score=96.5134,official_score_used_for_fit_or_reward=False,
    delivery_dir='C:/Users/huani/Desktop/Steel_Final5_20261001_2325/01_Codex1_C063_Bilinear',
    zip_sha256='4b4f78520ff146196e81d143acca2614e8028effdc8b6d6ed9a2f75518093eb4',
    csv_sha256='a938b5f777d4ca0935a4296cb15d64257ba3a07fb93a5a59a25dfdfdd53f9f0c',
    actual_delivery_only_result_csv=True,research_source_or_recipe_found=False,
    current_dev_parent='actual canonical local T2, not C063/W07',
    unauthed_web_404_not_proof_repo_absent=True,
    required='Locate immutable C063 source, frozen recipe and W07 ancestor, then lawful matched local refit; cannot reverse-engineer from test CSV',
    improvement_over_C063_not_established=True))
print('Actual completed V5 status and stronger-control limitation recorded')
