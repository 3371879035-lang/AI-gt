"""One exact model-authored function-train pair; admission does not imply gain."""
from pathlib import Path
import sys,ast
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'reviews'))
from runner import read,put,sha,now
from approve_recovery_and_local_rfm import start

def main():
    s=ROOT/'model_dream/after_corruption_diagnostic_feedback';h=s/'actual_engineering/run.py'
    assert sha(s/'main.py')=='37f846a4926eeea1477780419ec498df3c0a5531efd3ed596f5504ba55f143cf'
    assert sha(h)=='84f868aeb950925c2bc22983cd0dc6e4cf792bd0b6397504804a286a7ffee55d'
    manifest=read(s/'MANIFEST.json');p=read(s/'PROPOSAL.json')
    assert all(sha(s/n)==v for n,v in manifest['files'].items())
    assert all(sha(ROOT/n)==v for n,v in p['input_bindings'].items())
    independent_path=ROOT/'reviews/FUNCTION_TRAIN_COUNT_REPAIR_INDEPENDENT_SOURCE_REVIEW.json'
    independent=read(independent_path)
    assert independent['blocker_count']==0
    mechanical=read(s/'engineering_count_fix/COUNT_CONTRACT_REPORT.json')
    assert mechanical['status']=='MECHANICAL_COUNT_RECEIPT_CONTRACT_PASS'
    assert mechanical['check_count']==32 and mechanical['linear_solves_in_this_test']==25
    assert mechanical['main_sha256']==sha(s/'main.py') and mechanical['helper_sha256']==sha(h)
    assert not mechanical['model_fit'] and not mechanical['real_data_read']
    budget=read(s/'PROTOCOL.json')['budgets']
    assert (budget['engineering_fits'],budget['engineering_origin_solves'],budget['engineering_origin_IRLS_solves'],budget['engineering_origin_ridge_initializations'])==(4,100,96,4)
    files=('main.py','synthetic_contracts.py','SYNTHETIC_REPORT.json','MODEL_DECISION.md','PROTOCOL.json','HISTORY_BINDINGS.json','PROPOSAL.json','actual_engineering/run.py','engineering_count_fix/count_contracts.py','engineering_count_fix/COUNT_CONTRACT_REPORT.json')
    for n in files:
        if n.endswith('.py'):ast.parse((s/n).read_text('utf8'))
    gate=ROOT/'reviews/FUNCTION_TRAIN_SOURCE_ROOT_REVIEW.json'
    put(gate,dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),
        source_files={n:sha(s/n) for n in files},engineering_helper_sha256=sha(h),proposal_sha256=sha(s/'PROPOSAL.json'),
        independent_review_sha256=sha(independent_path),source_manifest_all_hashes_verified=True,
        root_read_complete_main_helper_protocol_decision_synthetic_and_mechanical_contracts=True,
        actual_training_authorized=True,formal_training_authorized=False,fits_max=4,
        optimizer_epochs_max=1600,origin_solves_max=100,origin_IRLS_max=96,origin_ridge_initializations_max=4,
        outer_scored=False,outer_labels_nan=True,candidate=False,benefit_established=False,
        scientific_contract_evidence='44 prior-source scientific contracts; scientific AST unchanged except receipt diagnostics;32 current mechanical contracts, not a rerun of44',
        preserved_original_blocker='Original96 total-solves claim missed4ridge initializations; old report and source preserved; repaired total100',
        exact_control='Same additive origin and diagonal factors; control masks offdiagonal transitions. Effective capacity differs, field order is a schema convention, not physical sequence',
        baseline='W07 independent comparator; own additive stage0 is not a W07 parent anchor',
        limitations=['Physical positivity floor and support clipping require actual diagnostics','SmoothLAD initializer is finite IRLS, not certified global optimum','Epoch cap or patience is not stationary/global convergence','All development splits previously used'],
        CPU='Measured total-machine cap20/22;native1/worker;sequential unless actual7.5GiB and4idlecore admission',memory_reserve_gib=5))
    return start('function_train',h,gate,h.parent/'LAUNCH_STARTED.json')

if __name__=='__main__':
    if '--admit-only' in sys.argv:
        s=ROOT/'model_dream/after_corruption_diagnostic_feedback';h=s/'actual_engineering/run.py'
        gate=ROOT/'reviews/FUNCTION_TRAIN_SOURCE_ROOT_REVIEW.json'
        assert read(gate)['engineering_helper_sha256']==sha(h)
        print(start('function_train',h,gate,h.parent/'LAUNCH_STARTED.json'))
    else:print(main())
