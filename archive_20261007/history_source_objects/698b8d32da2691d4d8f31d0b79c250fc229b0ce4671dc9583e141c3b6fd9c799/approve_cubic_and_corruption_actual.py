"""Root gates two independently authored finite pilots after full source review."""
from pathlib import Path
import ast, json, sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'reviews'))
from runner import read, put, sha, now
from approve_recovery_and_local_rfm import start

def verify_files(source, files):
    for name, digest in files.items():
        p = source / name
        assert sha(p) == digest, str(p)
        if p.suffix == '.py':
            ast.parse(p.read_text('utf-8-sig'))

def bindings(items):
    for item in items:
        assert sha(Path(item['path'])) == item['sha256'], item['path']

def cubic():
    s = ROOT / 'model_dream/after_symbolic_topology_feedback'
    independent = ROOT / 'reviews/CUBIC_EDGE_FUNCTION_INDEPENDENT_SOURCE_REVIEW.json'
    assert sha(independent) == '3efd97813e23d5099b582e6f6d1f7f3d450197747535ab3fc79f80e947560916'
    review = read(independent)
    assert review['blocker_count'] == 0
    files = read(s / 'MANIFEST.json')['files']
    verify_files(s, files)
    verify_files(s, review['source_hashes'])
    history = read(s / 'HISTORY_BINDINGS.json')
    bindings(history)
    plan = read(s / 'PROPOSAL.json')
    verify_files(ROOT, plan['input_bindings'])
    assert sha(s/'main.py') == '6431b1c01d5a0d7486cbc7e79102e2d0c47f27bf42bab06a9e734a0d7a2518b1'
    helper = s/'actual_engineering/run.py'
    assert sha(helper) == '936ad691d9f87eb75083933a8ed4686c9c1a89d90539b881fcc3e7f91fc4dd34'
    gate = ROOT/'reviews/CUBIC_EDGE_FUNCTION_SOURCE_ROOT_REVIEW.json'
    put(gate, dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING', time=now(),
        source_files=files, engineering_helper_sha256=sha(helper), proposal_sha256=sha(s/'PROPOSAL.json'),
        independent_review_sha256=sha(independent), manifest_sha256=sha(s/'MANIFEST.json'),
        root_read_complete_main_helper_protocol_tests_history_and_independent_review=True,
        verified_history_bindings=len(history), actual_training_authorized=True, formal_training_authorized=False,
        scope='One dev0 learned-versus-frozen first cubic-edge pair, original worker selection and own-fit refit; four fits and at most480 optimizer updates.',
        pending_actual_checks=review['remaining_actual_checks_required_before_result_claim'],
        epoch1_equal_function=True, treatment_capacity_not_matched=True,
        outer_targets_nan=True, outer_scored=False, candidate=False, benefit_established=False,
        full_author_KAN_reproduction=False, native_threads=1, memory_reserve_gib=5, total_cpu_cap=20))
    return start('cubic_edge_function', helper, gate, helper.parent/'START.json')

def corruption():
    s = ROOT/'model_dream/after_hinge_broader_search'
    independent = ROOT/'reviews/CORRUPTION_ORIGIN_INDEPENDENT_SOURCE_REVIEW.json'
    assert sha(independent) == 'a9daffb33de17a9203dd73f82107aeda35e47e90ddb31cb864bb2dd05e064aa2'
    review=read(independent)
    assert review['confirmed_blocker_count']==0
    files=read(s/'SOURCE_MANIFEST.json')
    verify_files(s, files)
    verify_files(s, review['reviewed_hashes'])
    history=read(s/'HISTORY_BINDINGS.json')
    bindings(history['bindings'])
    common=s/'actual_engineering/SOURCE/common.py'
    tree=ast.parse(common.read_text('utf-8'))
    inputs=next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='INPUTS' for t in n.targets))
    verify_files(ROOT,inputs)
    assert sha(s/'corruption_origin.py')=='94a32f3335b8d765cb391dbfe40896acf02e90e07b656186cc6d8454f858ddba'
    names=('corruption_origin.py','synthetic_contracts.py','numeric_contracts.py','fresh_cold.py','PROPOSAL.json','MODEL_DECISION.md','HISTORY_BINDINGS.json','SYNTHETIC_REPORT.json','NUMERIC_REPORT.json')
    helpers={n:sha(s/'actual_engineering'/n) for n in ('SOURCE/common.py','SOURCE/worker.py','SOURCE/launch.py')}
    gate=ROOT/'reviews/CORRUPTION_ORIGIN_SOURCE_ROOT_REVIEW.json'
    put(gate,dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),
        source_files={n:sha(s/n) for n in names},actual_engineering_source_files=helpers,
        source_manifest_sha256=sha(s/'SOURCE_MANIFEST.json'),independent_review_sha256=sha(independent),
        root_read_complete_model_helpers_synthetic_numeric_history_proposal_and_independent_review=True,
        verified_history_bindings=len(history['bindings']),verified_manifest_entries=len(files),
        actual_training_authorized=True,formal_training_authorized=False,
        scope='One dev0 aligned-versus-shuffled hidden corruption detector pair; original worker selection and own-fit refit, four fits maximum640 pretrain-plus-finetune epochs.',
        pending_actual_checks=review['remaining_actual_checks'],
        control_gradient_capacity_not_matched=True,full_VIME_reproduction=False,
        pretraining_targets_unused=True,outer_targets_nan=True,outer_scored=False,candidate=False,benefit_established=False,
        native_threads=1,memory_reserve_gib=5,total_cpu_cap=20))
    helper=s/'actual_engineering/SOURCE/launch.py'
    return start('corruption_origin',helper,gate,s/'actual_engineering/LAUNCH_STARTED.json')

def exchange():
    s=ROOT/'model_dream/target_balance_frontier'
    independent=ROOT/'reviews/CROSS_TARGET_EXCHANGE_INDEPENDENT_SOURCE_REVIEW.json'
    assert sha(independent)=='23c5cadc27d9af4b55d184ba7b2bccc6f5867f93be49ef9f43df757b2a5018e9'
    repair=read(s/'HELPER_REPAIR_REPORT.json')
    assert sha(s/'HELPER_REPAIR_REPORT.json')=='bde4eec73346c992e910ae010dc34289b3b49167c4fcf80228761e32c3fa1e5f'
    assert repair['scientific_config_and_budget_unchanged'] and repair['actual_fit_calls']==0
    assert repair['execution_guard_contracts'] if 'execution_guard_contracts' in repair else repair['execution_contracts']==26
    files=read(s/'SOURCE_MANIFEST.json')
    if 'files' in files:files=files['files']
    verify_files(s,files)
    assert sha(s/'cross_target_exchange.py')=='c65ed2a285263747e552b06a1e5cb187b8ae0d2ccf2ebeaacac2ebda06c8cc5a'
    helper=s/'actual_engineering/run.py'
    assert sha(helper)=='09799b08874dea41e76fb600e379467138124a5e350e1125560f5504ad5ce867'
    for name in ('SYNTHETIC_CONTRACT_RESULTS.json','EXECUTION_CONTRACT_RESULTS.json'):
        report=read(s/name);assert report['status']=='PASS' and all(report['checks'].values())
    verify_files(s,read(s/'PROPOSAL.json')['source_files'])
    gate=ROOT/'reviews/CROSS_TARGET_EXCHANGE_SOURCE_ROOT_REVIEW.json'
    put(gate,dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),
        engineering_helper_sha256=sha(helper),source_files=files,
        independent_original_review_sha256=sha(independent),helper_repair_sha256=sha(s/'HELPER_REPAIR_REPORT.json'),
        root_read_complete_scientific_source_old_and_repaired_helper_protocol_synthetic_and_execution_tests=True,
        previous_execution_blockers_resolved_by_root_read_diff=True,old_helper_evidence_preserved=True,
        actual_training_authorized=True,formal_training_authorized=False,
        scope='One dev0 private-versus-cross-stitch paired both-target pilot; exactly four selection/own-fit refit calls, at most720 epochs; shared joint WMAPE selection clock.',
        terminal_selection_weights_retained=False,activity_and_cold_scope='selected selection and fixed-ownrefit states only',
        full_author_reproduction=False,outer_scored=False,outer_targets_nan=True,candidate=False,benefit_established=False,
        CPU_admission_sampled_not_atomic=True,native_threads=1,total_cpu_cap=20,memory_reserve_gib=5))
    return start('cross_target_exchange',helper,gate,helper.parent/'START.json')

if __name__=='__main__':
    arm=sys.argv[1]
    result={'cubic':cubic,'corruption':corruption,'exchange':exchange}[arm]()
    print(json.dumps(result,ensure_ascii=False))
