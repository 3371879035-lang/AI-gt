"""Exact source/readout gate for one finite model-authored Iron posterior pair."""
from pathlib import Path
import sys,ast
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'reviews'))
from runner import read,put,sha,now
from approve_recovery_and_local_rfm import start

def main():
    s=ROOT/'model_dream/after_cross_target_exchange_feedback';h=s/'actual_engineering/run.py'
    assert sha(s/'bayesian_partition.py')=='2ec5eec2cde0554f9c1407229165ff72fdf0727544e539d8a0da237fd6c148f7'
    assert sha(h)=='1f908e185b6696f5b5cd7d0831e0ac96dad4cc636d6687f56107500f0cd97727'
    manifest=read(s/'MANIFEST.json')
    assert all(sha(s/n)==v for n,v in manifest['source_files'].items())
    # These are exactly the helper's six pinned runtime inputs.
    inputs=read(ROOT/'model_dream/after_corruption_diagnostic_feedback/PROPOSAL.json')['input_bindings']
    assert all(sha(ROOT/n)==v for n,v in inputs.items())
    review=ROOT/'reviews/BAYESIAN_PARTITION_INDEPENDENT_SOURCE_REVIEW.json';independent=read(review)
    assert independent['blocker_count']==0 and independent['scientific_source_sha256']==sha(s/'bayesian_partition.py')
    assert independent['engineering_helper_sha256']==sha(h)
    synthetic=read(s/'SYNTHETIC_CONTRACT_RESULTS.json');mechanical=read(s/'EXECUTION_CONTRACT_RESULTS.json')
    assert synthetic['status']=='GENERATED_ONLY_PASS' and synthetic['count']==39
    assert synthetic['model_sha256']==sha(s/'bayesian_partition.py') and not synthetic['actual_data_or_models_loaded']
    assert mechanical['status']=='AST_ISOLATED_EXECUTION_CONTRACT_PASS' and mechanical['count']==38
    assert mechanical['helper_sha256']==sha(h) and not mechanical['actual_helper_imported']
    files=('bayesian_partition.py','actual_engineering/run.py','test_synthetic.py','test_execution_contracts.py','MODEL_DECISION.json','PROTOCOL.json','PROPOSAL.json','HISTORY_BINDINGS.json','SYNTHETIC_CONTRACT_RESULTS.json','EXECUTION_CONTRACT_RESULTS.json')
    for n in files:
        if n.endswith('.py'):ast.parse((s/n).read_text('utf8'))
    gate=ROOT/'reviews/BAYESIAN_PARTITION_SOURCE_ROOT_REVIEW.json'
    put(gate,dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),
        source_files={n:sha(s/n) for n in files},engineering_helper_sha256=sha(h),proposal_sha256=sha(s/'PROPOSAL.json'),
        runtime_input_hashes=inputs,independent_review_sha256=sha(review),source_manifest_all_hashes_verified=True,
        root_read_complete_main_helper_protocol_decision_synthetic_and_execution_contracts=True,
        actual_training_authorized=True,formal_training_authorized=False,fits_max=4,backfit_sweeps_max=640,
        outer_scored=False,outer_labels_nan=True,candidate=False,benefit_established=False,
        mechanism='Restricted collapsed grow/prune topology MH plus conditional leaf/noise Gibbs; finite predictive-mixture median',
        control='Identical40sweep burn; subsequently frozen topology with active leaf/noise inference; later RNG paths may diverge',
        baseline='Parent Time exact copy; parent Iron unused. Ownfit Iron median epoch0 is not the W07 anchor',
        limitations=['Gaussian likelihood does not optimize physicalL1','Finite160sweep chains do not certify posterior mixing or calibration','Ownfit median/std/variance-prior scale are empiricalBayes','Terminal selection coefficients not retained; cold checks selected and ownrefit only','JSONmodel source identity depends on exact helper/root gate','Fresh child identity formed in RAM but not persisted; do not claim saved PID/create/exe/cmd','CPU sampled admission is not atomic or continuous reservation','All development splits reused'],
        CPU='One native worker; measured total-machine cap20/22 before launch/stage/cold',memory_reserve_gib=5))
    return start('bayesian_partition',h,gate,h.parent/'START.json')

if __name__=='__main__':print(main())
