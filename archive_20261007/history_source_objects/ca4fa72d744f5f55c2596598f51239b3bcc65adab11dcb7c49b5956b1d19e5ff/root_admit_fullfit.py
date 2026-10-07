"""Root's one-shot source/packet admission; no model training or decoder."""
import ast
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

assert Path(sys.executable).resolve() == Path('D:/python/python.exe').resolve()
assert sys.flags.utf8_mode and sys.flags.dont_write_bytecode
draft_path = HERE/'NEW_FULLFIT_FREEZE_DRAFT_v3.json'
draft = read(draft_path)
assert draft['status'] == 'preparing' and draft['fullfit_authorized'] is False
assert draft['target_steps'] == 2000 and draft['seed'] == 263103
assert draft['method'] == 'tabm_mini_deepen' and draft['device'] == 'cuda:0'
assert draft['deployment_mix'] is None and draft['threads'] == 2
assert draft['scope'] == 'official_full_train_test'
assert draft['FIT_rows'] == 2754 and draft['test_rows'] == 322
assert draft['export_changed_target'] == 'tap_time_len' and draft['export_fixed_target'] == 'tap_iron'
assert draft['automatic_competition_upload'] is False and draft['automatic_retry'] is False
capsule = HERE/'capsule'
assert not any(p.is_symlink() for p in capsule.rglob('*'))
actual = {p.relative_to(capsule).as_posix() for p in capsule.rglob('*') if p.is_file()}
assert actual == set(draft['source_hashes']) | {'input_packet.pt', 'CAPSULE.json'}
for name, digest in draft['source_hashes'].items():
    assert sha(HERE/name) == sha(capsule/name) == digest, name
    ast.parse((capsule/name).read_text(encoding='utf-8'))
for name, digest in draft['export_source_hashes'].items():
    assert sha(HERE/name) == digest, name
    ast.parse((HERE/name).read_text(encoding='utf-8'))
assert sha(capsule/'input_packet.pt') == draft['packet_sha256'] == sha(HERE/'input_packet.pt')
assert sha(capsule/'CAPSULE.json') == draft['capsule_manifest_sha256']
for key in ('completed_batch_review', 'packet_and_recipe_gate', 'data_manifest',
            'release_identity_review', 'test_features', 'pre_feedback_scientific_question'):
    item = draft[key]
    assert sha(item['path']) == item['sha256'], key
gate = read(draft['packet_and_recipe_gate']['path'])
assert gate['passed'] and gate['packet_sha256'] == draft['packet_sha256']
assert gate['actual_AdamW_updates'] == gate['actual_backward_calls'] == 0
assert gate['complete_state_restore_byteexact'] and gate['query_X_change_leaves_initial_training_state_exact']
assert gate['inference_grouping_tolerance_passed'] and gate['GPU_context_created'] is False
assert gate['model_and_engine_byteexact_to_completed_inner_recipe']
for name in ('source/__init__.py', 'source/model.py', 'source/engine.py'):
    assert (HERE/name).read_bytes() == (HERE.parent/name).read_bytes()
old = (HERE.parent/'source/packet_contract.py').read_text(encoding='utf-8')
new = (HERE/'source/packet_contract.py').read_text(encoding='utf-8')
old_line = "    require(p['scope'] in {f'repeat_f{i}_inner' for i in range(3)}, 'Own-inner scope only')"
new_line = "    require(p['scope'] == 'official_full_train_test' and len(p['fit_ids']) == 2754 and len(p['query_ids']) == 322, 'Explicit official full-FIT diagnostic scope only')"
assert old.count(old_line) == 1 and new == old.replace(old_line,new_line)
assert sha(HERE.parent/'FREEZE_v3.json') == draft['parent_research_freeze_sha256']
old_freeze = read(HERE.parent/'FREEZE_v3.json')
for name, digest in {**old_freeze['worker_source_hashes'], **old_freeze['controller_source_hashes']}.items():
    assert sha(HERE.parent/name) == digest
baseline = draft['baseline']
assert baseline['type'] == 'fixed_E235_Iron_output_only_v1'
assert baseline['used_for_training_supervision'] is False and baseline['preserve_Iron_text_literally']
assert baseline['csv']['sha256'] == '0208ac203b37fc23c09905620287097567e9c78e555d4c6b0eb13d61c8c4c52c'
assert baseline['zip']['sha256'] == '010e0e6acd4cf612dd646fa9c77d6196f9af3f22444b02a343c8891a15cd4d7a'
for key in ('csv','zip','user_reported_official_receipt','canonical_Iron_comparison'):
    item = baseline[key]
    assert sha(item['path']) == item['sha256'], key
comparison = read(baseline['canonical_Iron_comparison']['path'])
assert comparison['passed'] and comparison['canonical_Iron_formatted_10dp_vs_E235_literal_exact_rows'] == 322
assert comparison['actual_AdamW_updates'] == comparison['actual_backward_calls'] == 0
question = read(draft['pre_feedback_scientific_question']['path'])
assert question['maximum_candidates'] == 1 and question['official_feedback_into_training_labels_epoch_mix_or_policy_reward'] is False
import torch
sys.path.insert(0,str(HERE))
from source.packet_contract import validate_packet
packet = torch.load(capsule/'input_packet.pt',map_location='cpu',weights_only=False)
validate_packet(packet)
assert set(packet) == {'schema','scope','fit_x22','fit_y_physical','query_x22','fit_ids','query_ids',
                       'feature_names','target_names','transforms','provenance','query_truth_physically_absent'}
assert packet['query_truth_physically_absent'] is True and not torch.cuda.is_initialized()
review = {
    'schema':'root_single_diagnostic_fullfit_source_admission_v1',
    'reviewed_at_utc':datetime.now(timezone.utc).isoformat(),
    'passed':True, 'fullfit_launch_authorized':True,
    'maximum_fullfit_runs':1, 'target_steps':2000,
    'source_hashes':draft['source_hashes'], 'export_source_hashes':draft['export_source_hashes'],
    'packet_sha256':draft['packet_sha256'], 'capsule_manifest_sha256':draft['capsule_manifest_sha256'],
    'draft_sha256':sha(draft_path),
    'pre_feedback_question_sha256':draft['pre_feedback_scientific_question']['sha256'],
    'exact_E235_Iron_column_bound':True,
    'model_and_engine_byteexact_to_audited_completed_recipe':True,
    'old_research_source_scope_freeze_unchanged':True,
    'query_truth_physically_absent':True,
    'fresh_saved_new_model_decoders_required':2,
    'fresh_CSV_ZIP_reproduction_processes_required':2,
    'root_admission_AdamW_updates':0,'root_admission_backward_calls':0,
    'GPU_context_created_by_root_admission':False,
    'fullfit_has_not_run_in_this_review':True,
    'entire_E235_model_source_rebuilt':False,
    'classification':'ONE human-authorized diagnostic only; no matched-parent gain or official score claimed',
    'automatic_competition_upload':False
}
output = HERE/'ROOT_FULLFIT_SOURCE_REVIEW.json'
with output.open('x',encoding='utf-8') as stream:
    json.dump(review,stream,ensure_ascii=False,indent=2,allow_nan=False)
    stream.write('\n')
print(json.dumps({'root_review':str(output),'sha256':sha(output),'passed':True,'fullfit_launch_authorized':True}))
