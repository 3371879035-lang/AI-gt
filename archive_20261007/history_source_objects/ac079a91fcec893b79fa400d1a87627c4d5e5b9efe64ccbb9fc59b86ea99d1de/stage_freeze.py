"""Prepare a separate diagnostic capsule/draft, or adopt an actual root approval.

No training, inference, network transfer or competition upload occurs here.
"""
import argparse
import ast
import csv
import json
import math
from pathlib import Path
import shutil
from source.packet_contract import sha, write_new, hash_text_ids

HERE = Path(__file__).resolve().parent
STUDY = HERE.parent
GPU = STUDY.parent
SOURCE_FILES = ('source/__init__.py','source/packet_contract.py','source/model.py','source/engine.py','fullfit_worker.py')
EXPORT_FILES = ('package_candidate.py','prepare_packet.py','check_packet_and_recipe.py','stage_freeze.py')
DRAFT_NAME = 'NEW_FULLFIT_FREEZE_DRAFT_v3.json'
REMOTE_ROOT = '/home/ubuntu/ai_gt_gpu_20261003/model_dream_cycle_v1/diagnostic_time_mini_v1'
E235_ROOT = GPU.parent/'deepseek_five_audit_20261002'
E235_CSV_SHA = '0208ac203b37fc23c09905620287097567e9c78e555d4c6b0eb13d61c8c4c52c'
E235_ZIP_SHA = '010e0e6acd4cf612dd646fa9c77d6196f9af3f22444b02a343c8891a15cd4d7a'

def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def ref(path): return {'path':str(path),'sha256':sha(path)}

def prepare():
    capsule = HERE/'capsule'
    data = read(HERE/'DATA_MANIFEST.json')
    gate = read(HERE/'PACKET_AND_RECIPE_GATE.json')
    assert gate['passed'] is True and gate['packet_sha256'] == data['packet_sha256']
    assert gate['actual_AdamW_updates'] == gate['actual_backward_calls'] == 0
    assert sha(HERE/'input_packet.pt') == data['packet_sha256']
    sources = {n:sha(HERE/n) for n in SOURCE_FILES}
    for name in SOURCE_FILES+EXPORT_FILES: ast.parse((HERE/name).read_text(encoding='utf-8'))
    for name,digest in gate['source_hashes'].items(): assert sources[name] == digest
    manifest = {'schema':'diagnostic_time_mini_fullfit_capsule_v1','scope':'official_full_train_test',
        'source_hashes':sources,'packet_sha256':data['packet_sha256'],
        'FIT_rows':2754,'test_rows':322,'test_targets_physically_absent':True,
        'parent_research_freeze_sha256':sha(STUDY/'FREEZE_v3.json'),
        'data_manifest_sha256':sha(HERE/'DATA_MANIFEST.json')}
    if capsule.exists():
        assert read(capsule/'CAPSULE.json') == manifest
        for name,digest in sources.items(): assert sha(capsule/name) == digest
        assert sha(capsule/'input_packet.pt') == data['packet_sha256']
        manifest_sha = sha(capsule/'CAPSULE.json')
    else:
        capsule.mkdir(exist_ok=False)
        for name in SOURCE_FILES+('input_packet.pt',):
            target = capsule/name;target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(HERE/name,target)
        manifest_sha = write_new(capsule/'CAPSULE.json',manifest)
    assert {p.relative_to(capsule).as_posix() for p in capsule.rglob('*') if p.is_file()} == set(SOURCE_FILES)|{'input_packet.pt','CAPSULE.json'}
    baseline_csv = E235_ROOT/'e235_artifact/independent_1/result.csv'
    baseline_zip = E235_ROOT/'e235_artifact/independent_1/求放过_bf_tap_predict_round2.zip'
    receipt = E235_ROOT/'OFFICIAL_RECEIPTS_USER_REPORTED_20261003.json'
    comparison = HERE/'CANONICAL_VS_E235_IRON_COMPARISON.json'
    assert sha(baseline_csv) == E235_CSV_SHA and sha(baseline_zip) == E235_ZIP_SHA
    with baseline_csv.open(encoding='utf-8-sig',newline='') as stream: rows = list(csv.reader(stream))
    assert rows[0] == ['sample_id','pred_tap_iron','pred_tap_time_len'] and len(rows) == 323
    assert all(len(row) == 3 for row in rows)
    assert hash_text_ids([row[0] for row in rows[1:]]) == data['ordered_test_ids_sha256']
    assert all(math.isfinite(float(value)) and float(value) > 0 for row in rows[1:] for value in row[1:])
    compared = read(comparison)
    assert compared['passed'] is True and compared['canonical_Iron_formatted_10dp_vs_E235_literal_all_exact'] is True
    assert compared['canonical_Iron_formatted_10dp_vs_E235_literal_exact_rows'] == 322
    assert compared['E235_CSV_sha256'] == E235_CSV_SHA and compared['E235_ZIP_sha256'] == E235_ZIP_SHA
    assert compared['ordered_test_ids_sha256'] == data['ordered_test_ids_sha256']
    assert compared['actual_AdamW_updates'] == compared['actual_backward_calls'] == 0 and compared['GPU_context_initialized'] is False
    official = read(receipt)
    assert official['original_platform_receipt_independently_fetched'] is False and official['split'] == 'synthetic_round2_v2'
    assert len([r for r in official['receipts'] if r['candidate'] == 'E235_WarmExpertSharpness_FullRefit'
                and r['csv_sha256'] == E235_CSV_SHA and r['zip_sha256'] == E235_ZIP_SHA]) == 1
    question = HERE/'ROOT_DIAGNOSTIC_QUESTION_PRE_FEEDBACK.json'
    fixed_question = read(question)
    assert fixed_question['E235_CSV_sha256'] == E235_CSV_SHA and fixed_question['E235_ZIP_sha256'] == E235_ZIP_SHA
    assert fixed_question['maximum_candidates'] == 1 and fixed_question['official_feedback_into_training_labels_epoch_mix_or_policy_reward'] is False
    baseline = {'type':'fixed_E235_Iron_output_only_v1','candidate':'E235_WarmExpertSharpness_FullRefit',
        'csv':ref(baseline_csv),'zip':ref(baseline_zip),'user_reported_official_receipt':ref(receipt),
        'canonical_Iron_comparison':ref(comparison),'preserve_Iron_text_literally':True,
        'used_for_training_supervision':False,'entire_E235_model_source_rebuilt':False,
        'canonical_Iron_formatted_10dp_all_322_matches_exact_E235_copy':True,
        'official_baseline_correspondence':'Exact user-submitted E235 copy and fixed Iron column; score is user-transcribed, not independently fetched.'}
    # Exercise the actual export's closed-schema/reference loader without a model.
    from package_candidate import fixed_baseline
    import numpy as np
    probe = {'baseline':baseline,'ordered_test_ids_sha256':data['ordered_test_ids_sha256'],
             'pre_feedback_scientific_question':ref(question)}
    iron_text,_,_ = fixed_baseline(probe,np.asarray([row[0] for row in rows[1:]]))
    assert iron_text == [row[1] for row in rows[1:]]
    plan = {'schema':'diagnostic_time_mini_fullfit_freeze_v1','status':'preparing','fullfit_authorized':False,
        'source_hashes':sources,'export_source_hashes':{n:sha(HERE/n) for n in EXPORT_FILES},
        'packet_sha256':data['packet_sha256'],'capsule_manifest_sha256':manifest_sha,
        'method':'tabm_mini_deepen','target_steps':2000,'seed':263103,'device':'cuda:0','threads':2,
        'export_changed_target':'tap_time_len','export_fixed_target':'tap_iron','deployment_mix':None,
        'scope':'official_full_train_test','FIT_rows':2754,'test_rows':322,
        'ordered_test_ids_sha256':data['ordered_test_ids_sha256'],
        'parent_research_freeze_sha256':sha(STUDY/'FREEZE_v3.json'),
        'completed_batch_review':ref(STUDY/'reviews/ROOT_MODEL_DREAM_BATCH_CLOSED.json'),
        'packet_and_recipe_gate':ref(HERE/'PACKET_AND_RECIPE_GATE.json'),'data_manifest':ref(HERE/'DATA_MANIFEST.json'),
        'test_release':'synthetic_round2_v2_numbered_1','release_identity_review':data['release_identity_review'],
        'test_features':data['label_free_test_npz'],
        'baseline':baseline,'pre_feedback_scientific_question':ref(question),
        'completed_checkpoint_selection':{'step':2000,'methods':'shared complete own-inner Mini checkpoint, selected before official feedback',
            'three_fold_joint_scores':[95.93711564933182,95.86740469464222,95.96600296230824],
            'three_fold_Time_WMAPE':[.04017383538591991,.04035629955,.04125767491],
            'matched_sameFIT_coldT2_Time_WMAPE':[.03529593767,.03431703010,.03587486573],
            'local_signal_negative':True,'not_independent_confirmation':True},
        'scientific_question':'Observe official Time generalization of fixed full-FIT raw Mini with exactly the E235 submitted-copy Iron text held fixed; one weak diagnostic, not a claimed unique cause or improvement.',
        'limitations':['Fixed2000 updates correspond to fewer epochs on2754 than1468 FIT; not a causal depth test.',
            'Full-FIT feature statistics and target units are refitted using official FIT only; data scope differs from own-inner.',
            'Only the fixed E235 Iron column and submitted artifact bytes are reproduced; no claim to reconstruct the entire E235 model source.',
            'One official aggregate point cannot identify a unique root cause or tune epochs/calibration.',
            'Organizer active website release not independently verified; user and README/template binding authorizes current numbered release.'],
        'fresh_decoder_audits_required':2,'fresh_final_export_processes_required':2,
        'fixed_E235_column_loader_exercised_without_model':True,
        'automatic_retry':False,'automatic_competition_upload':False,
        'current_nine_chain_source_packet_freeze_unchanged':True,'fullfit_or_export_already_executed':False,
        'root_choice_pending_other_diagnostic_acceptance':False,'root_review':None}
    path = HERE/DRAFT_NAME
    print(json.dumps({'draft':str(path),'sha256':write_new(path,plan),'capsule_manifest_sha256':manifest_sha,
                      'actual_updates':0,'actual_backward_calls':0,'fullfit_authorized':False}))

def finalize(review_path,output):
    draft = read(HERE/DRAFT_NAME)
    review = read(review_path)
    assert review['passed'] is True and review['fullfit_launch_authorized'] is True
    assert review['source_hashes'] == draft['source_hashes'] and review['packet_sha256'] == draft['packet_sha256']
    assert review['export_source_hashes'] == draft['export_source_hashes']
    assert review['draft_sha256'] == sha(HERE/DRAFT_NAME)
    for name,digest in draft['source_hashes'].items(): assert sha(HERE/'capsule'/name) == sha(HERE/name) == digest
    for name,digest in draft['export_source_hashes'].items(): assert sha(HERE/name) == digest
    assert sha(HERE/'capsule/CAPSULE.json') == draft['capsule_manifest_sha256']
    review_ref = {'path':REMOTE_ROOT+'/ROOT_FULLFIT_SOURCE_REVIEW.json',
                  'local_path':str(Path(review_path)),'sha256':sha(review_path)}
    draft.update(status='valid',fullfit_authorized=True,root_review=review_ref,
                 root_choice_pending_other_diagnostic_acceptance=False)
    output = Path(output)
    assert output.is_absolute() and output.parent == HERE and output.name == 'FULLFIT_FREEZE.json'
    print(json.dumps({'freeze':str(output),'sha256':write_new(output,draft),'training_dispatched':False}))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command',choices=['prepare','finalize']);parser.add_argument('--root-review');parser.add_argument('--output')
    args = parser.parse_args()
    if args.command == 'prepare': prepare()
    else:
        assert args.root_review and args.output
        finalize(args.root_review,args.output)

if __name__ == '__main__': main()
