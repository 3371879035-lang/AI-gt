"""Bounded read-only IC01 package/source audit. No third-party code import.

Hashes model bytes without deserializing them. No training, model inference,
SSH, process query, target reconstruction or writes to the other project.
"""
from pathlib import Path
import ast,csv,io,json,hashlib,math
from decimal import Decimal
import numpy as np

OUT=Path(__file__).resolve().parent
RELEASE=Path(r'D:\AI+钢铁2\research\20261003_causal_reset\releases\information_candidate')
KIT=Path(r'D:\AI+钢铁2\research\20261002_until22\user_requested_E235\MODEL_REPRODUCTION')
ATTACHMENT=Path(r'C:\Users\huani\Downloads\ca1f15ae-74a0-4469-9ef1-d74c927f4d0c_求放过-bf-tap-predict-round2.zip')
REFERENCE=Path(r'D:\AI+钢铁\research\deepseek_five_audit_20261002\e235_artifact\independent_1\求放过_bf_tap_predict_round2.zip')
BOUND=OUT.parent/'BOUND_OFFICIAL_RECEIPT.json'
CACHE={};TOTAL=0

def sha(path):
    global TOTAL
    p=Path(path).resolve()
    if str(p) not in CACHE:
        TOTAL+=p.stat().st_size
        if TOTAL>1024**3:raise ValueError('Bounded IC01 referenced-byte budget exceeded')
        h=hashlib.sha256()
        with p.open('rb') as f:
            for block in iter(lambda:f.read(1024**2),b''):h.update(block)
        CACHE[str(p)]=h.hexdigest()
    return CACHE[str(p)]

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def package(path):
    import zipfile
    with zipfile.ZipFile(path) as z:
        if z.namelist()!=['result.csv'] or z.testzip() is not None:raise ValueError('Unexpected package inventory/CRC')
        raw=z.read('result.csv')
    rows=list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
    if rows[0]!=['sample_id','pred_tap_iron','pred_tap_time_len']:raise ValueError('CSV columns')
    if any(len(r)!=3 for r in rows):raise ValueError('CSV width')
    if len(rows)!=323 or len({r[0] for r in rows[1:]})!=322:raise ValueError('CSV IDs/rows')
    if not all(math.isfinite(float(v)) and float(v)>0 for r in rows[1:] for v in r[1:]):raise ValueError('CSV numeric outputs')
    return raw,rows

source=read(RELEASE/'SOURCE_MANIFEST.json');bindings=read(RELEASE/'TRAIN_BINDINGS.json')
protocol=read(RELEASE/'PREDECLARED_PROTOCOL.json');decision=read(RELEASE/'MODEL_DECISION.json')
review=read(RELEASE/'FINAL_REVIEW.json');fit=read(RELEASE/'FULL_REFIT.json')
freeze=read(KIT/'DEPLOYMENT_FREEZE.json');refit=read(KIT/'evidence/FULL_REFIT.json')
official=read(BOUND);checks=[]

def check_group(name,records):
    failures=[]
    for path,expected in records:
        actual=sha(path)
        if actual!=expected:failures.append(dict(path=str(path),expected=expected,actual=actual))
    checks.append(dict(group=name,count=len(records),all_bytes_match=not failures,failures=failures))

check_group('candidate_frozen_source',[(RELEASE/n,v) for n,v in source['files'].items()])
check_group('explicit_IC01_external_bindings',[(Path(p),v) for p,v in source['external_bindings'].items()])
for name in ('E235_ARTIFACT_MANIFEST.json','PARAMETER_MANIFEST.json'):
    records=[]
    for relative,expected in read(KIT/name).items():
        p=(KIT/relative).resolve()
        if not p.is_relative_to(KIT.resolve()):raise ValueError('Manifest path escaped explicit E235 kit')
        records.append((p,expected))
    check_group(name,records)
entries=bindings['entries']
check_group('candidate13_initializer_checkpoint_metadata_source',[(Path(e[k+'_path']),e[k+'_sha256'])
    for e in entries for k in ('checkpoint','metadata','source')])
entry_meta=[]
for e in entries:
    m=read(e['metadata_path'])
    entry_meta.append(dict(member_id=e['member_id'],coefficient=e['coefficient'],
        declared_full_FIT_IDs_exact=m['fit_idx']==list(range(2754)),
        declared_FIT_labels_only=m['fit_labels_only'] is True,
        declared_no_evaluation_labels=m['evaluation_labels_used'] is False,
        declared_no_query_targets=m['query_target_fields'] is False,
        source_weights_hashes_match=m['source_sha256']==e['source_sha256'] and m['weights_sha256']==e['checkpoint_sha256']))
origin_manifest=read(Path(next(p for p in source['external_bindings'] if p.endswith('warm_experts\\dev0\\manifest.json'))))
original_entries=origin_manifest['refit']['entries']
entry_order_coeff_same=[(e['member_id'],e['coefficient']) for e in entries]==[
    (e['member_id'],e['coefficient']) for e in original_entries]

candidate_raw,candidate_rows=package(ATTACHMENT)
release_raw,release_rows=package(RELEASE/'package/求放过_bf_tap_predict_round2.zip')
reference_raw,reference_rows=package(REFERENCE)
iron_exact=all(a[1]==b[1] for a,b in zip(candidate_rows[1:],reference_rows[1:]))
id_exact=all(a[0]==b[0] for a,b in zip(candidate_rows[1:],reference_rows[1:]))
changes=sum(a[2]!=b[2] for a,b in zip(candidate_rows[1:],reference_rows[1:]))

same_sources={n:sha(RELEASE/n)==sha(KIT/n) for n in ('warm_sharpness.py','sharpness.py','deployment_scope.py')}
warm=ast.parse((RELEASE/'warm_sharpness.py').read_text(encoding='utf-8-sig'))
original_warm=ast.parse((KIT/'warm_sharpness.py').read_text(encoding='utf-8-sig'))
classes=lambda tree:{node.name:ast.dump(node,include_attributes=False) for node in tree.body if isinstance(node,ast.ClassDef)}
graph_ast_same={name:classes(warm)[name]==classes(original_warm)[name] for name in ('JointNetwork','JointExperts')}
pure_id_list=[]
with (KIT/'data/train_samples.csv').open(encoding='utf-8-sig',newline='') as f:
    reader=csv.DictReader(f)
    for row in reader:pure_id_list.append(row['sample_id'])
rowhash=hashlib.sha256(np.asarray(pure_id_list).astype('U').tobytes()).hexdigest()
rng=np.random.default_rng(bindings['seed']);rng.random((2754,13));h=hashlib.sha256()
for _ in range(11):h.update(rng.permutation(2754).astype('<i8').tobytes())
permutation=h.hexdigest()
repair=read(RELEASE/'EXPORT_REPAIR_ROOT_GATE.json')
check_group('zero_fit_export_repair_sources',[(RELEASE/'run_cold_export_v2.py',repair['helper_sha256']),
    (RELEASE/'run_information_candidate.py',repair['original_helper_sha256'])])
check_group('candidate_and_reference_saved_model_bytes',[(RELEASE/'model.joblib',review['model_sha256']),
    (KIT/'e235_model.joblib',refit['model_sha256'])])

start=read(RELEASE/'train_START.json');gate=read(RELEASE/'ROOT_EXECUTION_GATE.json')
from datetime import datetime
approval=datetime.fromisoformat(gate['time']).timestamp()
score=Decimal(official['receipt']['total_score']);base=Decimal(official['reference']['score'])
delta=score-base;time_delta=Decimal(official['receipt']['wmape_time'])-Decimal(official['reference']['wmape_time'])
guard=Decimal(str(decision['predeclared_receipt_decisions']['rounding_guard_score_points']))
result=dict(schema='IC01_independent_readonly_aggregate_review_v1',
    candidate='IC01_E235ExactGraph_NoSharpness_Fixed11',
    no_thirdparty_code_executed_or_imported=True,no_model_deserialization=True,
    new_training_updates=0,new_model_inference=0,SSH_calls=0,processes_queried=0,
    thirdparty_files_modified=0,own_GPU_controller_changed=False,
    package_identity=dict(attachment_zip_sha256=sha(ATTACHMENT),release_zip_sha256=sha(RELEASE/'package/求放过_bf_tap_predict_round2.zip'),
        CSV_sha256=hashlib.sha256(candidate_raw).hexdigest(),attachment_release_bytes_exact=ATTACHMENT.read_bytes()==(RELEASE/'package/求放过_bf_tap_predict_round2.zip').read_bytes(),
        member_only_result_csv=True,rows=322,ID_order_exact_to_own_E235=id_exact,all_Iron_literal_exact=iron_exact,
        Time_changed_rows=changes,all_numeric_outputs_finite_positive=True,
        QA_matches_declared_filehashes=sha(ATTACHMENT)==review['zip_sha256'] and hashlib.sha256(candidate_raw).hexdigest()==review['csv_sha256']),
    bound_human_official_receipt=dict(path=str(BOUND),sha256=sha(BOUND),organizer_website_retrieved_by_this_review=False,
        split=official['receipt']['split'],answer_sha256=official['receipt']['answer_sha256'],samples=322,
        score=str(score),reference_score=str(base),score_delta=str(delta),Time_WMAPE_delta=str(time_delta),
        Iron_WMAPE_delta=str(Decimal(official['receipt']['wmape_iron'])-Decimal(official['reference']['wmape_iron'])),
        joint_score_formula_consistent=delta==-Decimal(50)*time_delta,
        same_answer_identity_human_reported=official['receipt']['answer_sha256']==official['reference']['answer_sha256']),
    independent_byte_checks=checks,
    pairing_support=dict(same_warm_sharpness_step_and_deployment_validator_bytes=same_sources,
        same_graph_AST=graph_ast_same,initializers_13_checkpoint_bytes_bound=True,
        entry_order_and_coefficients_same_to_frozen_original_manifest=entry_order_coeff_same,
        initializer_origin_metadata_summary=entry_meta,
        original_and_candidate_fixed_settings_differ_only_radius={k:(freeze['settings'].get(k),bindings['settings'].get(k))
            for k in set(freeze['settings'])|set(bindings['settings']) if freeze['settings'].get(k)!=bindings['settings'].get(k)},
        candidate_seed=bindings['seed'],reference_seed=freeze['seed'],
        row_order_sha256_matches_recomputed_current_bound_train_IDs=rowhash==bindings['row_order_sha256'],
        permutation_sha256_matches_recomputed_current_numpy=permutation==bindings['permutation_sha256'],
        parent_NPZ_hash_matches=sha(KIT/'evidence/full_training_row_excluding_baseline.npz')==bindings['parent_npz_sha256'],
        expected_optimizer_updates=11*math.ceil(2754/128),recorded_expected_optimizer_updates=bindings['expected_optimizer_updates'],
        candidate_initial_state_sha256_recorded_only=bindings['initial_state_sha256'],
        original_initial_state_tensor_replay_performed=False,
        original_fullfit_training_repeated_for_this_comparison=False,
        complete_pair_training_trajectory_rebuilt=False,
        cold_saved_model_inference_repeated_by_this_review=False,
        intended_gradient_evaluations_per_update=[2,1],compute_wall_clock_matched=False),
    predeclaration=dict(MODEL_DECISION_sha256=sha(RELEASE/'MODEL_DECISION.json'),
        threshold_bound_in_frozen_source_manifest=sha(RELEASE/'MODEL_DECISION.json')==source['files']['MODEL_DECISION.json'],
        predeclared_guard=str(guard),meaning='operational relevance threshold, not statistical significance',
        gate_and_start_source_hashes_match=gate['source_manifest_sha256']==sha(RELEASE/'SOURCE_MANIFEST.json')==start['source_manifest_sha256'],
        recorded_gate_precedes_train_start=approval<start['time_unix'],
        independently_timestamp_attested=False,outcome='worse' if delta < -guard else 'better' if delta>guard else 'unresolved'),
    saved_curve_only_observation=dict(candidate_epoch0_MAE=fit['curves'][0]['train_time_mae'],
        reference_epoch0_MAE=refit['curves'][0]['train_time_mae'],
        candidate_epoch11_MAE=fit['curves'][-1]['train_time_mae'],
        reference_epoch11_MAE=refit['curves'][-1]['train_time_mae'],
        candidate_minus_reference_epoch11_MAE=fit['curves'][-1]['train_time_mae']-refit['curves'][-1]['train_time_mae'],
        training_not_independent_validation=True,curves_recomputed_from_weights=False),
    conclusion='Keep E235-SAM as working strong comparison for this fixed warm-expert line; fixed11 ordinary-gradient is not shown equivalent. Conditional finite mechanism outcome only.',
    unproved=['universal SAM benefit','GPU hardware cause','sufficient model depth','unique overfitting cause','multi-seed robustness','complete paired training replay','samplewise hidden labels'],
    unrelated_our_SP1=dict(IC01_is_SP1=False,SP1_official_score=None),
    official_feedback_used_for_fit_epoch_radius_mixture_or_policy=False,
    bounded_files_hashed=len(CACHE),bounded_bytes_hashed=TOTAL)
path=OUT/'INDEPENDENT_REVIEW.json'
with path.open('x',encoding='utf-8') as f:json.dump(result,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps(dict(path=str(path),sha256=sha(path),package_identity=result['package_identity'],
    all_declared_filehashes_match=all(c['all_bytes_match'] for c in checks),
    pairing_key_checks={k:result['pairing_support'][k] for k in ('same_warm_sharpness_step_and_deployment_validator_bytes',
        'entry_order_and_coefficients_same_to_frozen_original_manifest','row_order_sha256_matches_recomputed_current_bound_train_IDs',
        'permutation_sha256_matches_recomputed_current_numpy','parent_NPZ_hash_matches')},
    declared_source_mismatches=[c for c in checks if not c['all_bytes_match']],predeclaration=result['predeclaration'],
    saved_curve=result['saved_curve_only_observation'],files=len(CACHE),bytes=TOTAL),ensure_ascii=False,indent=2))
