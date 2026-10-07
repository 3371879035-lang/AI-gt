"""One independent model source passes root review for paired dev0 engineering."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import put,read,sha,now
H=ROOT/'model_dream/after_heredity_feedback'
for n,h in read(H/'SOURCE_MANIFEST.json')['files'].items():assert sha(H/n)==h
assert sha(H/'sliced_covariance.py')=='679c5fa2a11e6b3edc5848d7880320d5bec361a08afe031e2b70f81693bfbd61'
assert read(H/'SYNTHETIC_REPORT.json')['contract_groups']==11
put(ROOT/'reviews/SLICE_COVARIANCE_SOURCE_ROOT_REVIEW.json',dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),source_files=read(H/'SOURCE_MANIFEST.json')['files'],root_read_actual_source_tests_proposal_model_decision_history_audit=True,synthetic_contract_groups=11,history_completed_jobs_verified_by_model=4,causal_change='Fit residual label-slice conditional covariance subspace vs PCA, same projected dimension/whitening/nominal bypass/neural head/init/deterministic physical risk.',budget=read(H/'PROPOSAL.json')['config_common'],seed=2026100301,stage_scope='One dev0 paired worker.learning_calls selection→ownrefit; decode only train_idx targets and outer targets NaN; no outer score.',required_real_measurements='Moment spectrum, fitted projector selection/refit motion, actualcurves, positivity/finiteness/Iron unchanged and same/fresh bitwisecold replay; RAM.',historical_development_reused=True,full_paper_reproduction=False,unknown_benefit=True,formal_freeze_authorized=False,live_D1_changes_authorized=False,minimum_available_GiB=5))
print('P6 source approved for actual paired engineering only')
