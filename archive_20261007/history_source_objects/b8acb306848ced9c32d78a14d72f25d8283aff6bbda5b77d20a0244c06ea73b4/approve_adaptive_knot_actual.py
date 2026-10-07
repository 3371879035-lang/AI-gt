"""Exact source gate and one bounded launch after root and independent reading."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'reviews'))
from runner import read,put,sha,now
from approve_recovery_and_local_rfm import start

def main():
    s=ROOT/'model_dream/after_cubic_depth_feedback';h=s/'actual_engineering/run.py'
    manifest=read(s/'MANIFEST.json');proposal=read(s/'PROPOSAL.json')
    assert all(sha(s/n)==v for n,v in manifest['files'].items())
    assert all(sha(ROOT/n)==v for n,v in proposal['input_bindings'].items())
    old=read(ROOT/proposal['prior_common_prefix_curves'])['selection'];assert len(old)==122
    review=ROOT/'reviews/ADAPTIVE_KNOT_DEPTH_INDEPENDENT_SOURCE_REVIEW.json'
    independent=read(review);assert independent['blocker_count']==0
    assert independent['source_sha256']==sha(s/'main.py')
    assert independent['engineering_helper_sha256']==sha(h)
    synthetic=read(s/'SYNTHETIC_REPORT.json')
    assert synthetic['status']=='SYNTHETIC_ONLY_PASS' and len(synthetic['groups'])==9
    assert synthetic['source_sha256']==sha(s/'main.py') and not synthetic['official_data_loaded']
    assert proposal['budget']['optimizer_updates_total_max']==6400
    files={n:sha(s/n) for n in ('main.py','synthetic_contracts.py','MODEL_DECISION.md','PROTOCOL.md','PROPOSAL.json','SYNTHETIC_REPORT.json','HISTORY_BINDINGS.json','actual_engineering/run.py')}
    gate=ROOT/'reviews/ADAPTIVE_KNOT_DEPTH_SOURCE_ROOT_REVIEW.json'
    put(gate,dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),
        source_files=files,engineering_helper_sha256=sha(h),proposal_sha256=sha(s/'PROPOSAL.json'),
        independent_review_sha256=sha(review),root_read_complete_source_helper_protocol_decision_synthetic_contracts=True,
        source_manifest_all_hashes_verified=True,prior_common_prefix_rows_verified=122,
        actual_training_authorized=True,formal_training_authorized=False,
        fits_max=4,optimizer_updates_max=6400,relocations_max=32,
        outer_scored=False,outer_labels_nan=True,candidate=False,benefit_established=False,
        numerical_prefix_replay_tolerance=1e-10,actual_bitwise_prefix_not_required_or_established=True,
        synthetic_prefix_prediction_error=synthetic['groups'][0]['max_error'],
        identity_evidence='Root exact launcher PID/create/exe/cmd plus exclusive helper START; per-arm PROCESS is an identity summary only',
        transport='Approximate fixed-anchor projection; measure drift and floors, not exact preservation',
        stopping='Fit-only empirical stationarity or bounded cap; not convergence certificate',
        CPU='Measured total-machine admission up to20/22, native1/worker; not continuous saturation',memory_reserve_gib=5))
    return start('adaptive_knot_depth',h,gate,h.parent/'START.json')

if __name__=='__main__':print(main())
