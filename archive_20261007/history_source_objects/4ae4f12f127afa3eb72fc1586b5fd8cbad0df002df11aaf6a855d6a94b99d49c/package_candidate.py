"""Exact E235 Iron text + audited new Mini Time. Never reads scoring labels.

The fixed Iron column is an output-only, byte-bound reference. It is never
provided to the new model, packet, risk, optimizer or checkpoint selection.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import zipfile
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
import numpy as np
from source.packet_contract import sha, tree_hash, write_new, require, hash_text_ids

HERE = Path(__file__).resolve().parent
HEADER = ['sample_id','pred_tap_iron','pred_tap_time_len']
ZIP_NAME = '求放过_bf_tap_predict_round2.zip'

def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def offline():
    def denied(*a,**k): raise RuntimeError('Offline diagnostic export cannot use a network')
    socket.create_connection = denied
    socket.socket.connect = denied
    socket.socket.connect_ex = denied

def preflight(freeze_path, result_path, audit_paths):
    freeze = read(freeze_path)
    require(freeze['schema'] == 'diagnostic_time_mini_fullfit_freeze_v1' and freeze['status'] == 'valid'
            and freeze['fullfit_authorized'] is True, 'Separate authorized diagnostic freeze')
    require(freeze['export_source_hashes']['package_candidate.py'] == sha(__file__), 'Frozen package source')
    for name,digest in freeze['export_source_hashes'].items():
        require(sha(HERE/name) == digest, 'Frozen export source '+name)
    for name,digest in freeze['source_hashes'].items():
        require(sha(HERE/name) == digest, 'Frozen diagnostic model source '+name)
    root = freeze['root_review']
    root_local = root.get('local_path',root['path'])
    require(sha(root_local) == root['sha256'] and read(root_local)['passed'] is True, 'Actual root gate')
    result = read(result_path)
    require(result['status'] == 'complete' and result['completed_steps'] == result['AdamW_steps_this_process']
            == result['backward_calls_this_process'] == 2000, 'New completed fixed2000 fullfit')
    require(result['source_freeze_sha256'] == sha(freeze_path) and result['packet_sha256'] == freeze['packet_sha256']
            and result['source_hashes'] == freeze['source_hashes'], 'Model receipt freeze identity')
    record = result['checkpoint_records'][-1]
    require(record['step'] == 2000, 'Only selected complete checkpoint')
    identities = []
    for path in audit_paths:
        audit = read(path)
        require(audit['passed'] is True and audit['fresh_decoder_byteexact'] is True
                and audit['training_state_unchanged'] is True and audit['actual_AdamW_updates'] == audit['actual_backward_calls'] == 0, 'Fresh saved decoder gate')
        for key,value in {'result_sha256':sha(result_path),'source_freeze_sha256':sha(freeze_path),
            'source_hashes':freeze['source_hashes'],'packet_sha256':freeze['packet_sha256'],
            'checkpoint_sha256':record['checkpoint_sha256'],'prediction_sha256':record['prediction_sha256'],
            'complete_state_sha256':record['complete_state_sha256'],'prediction_array_sha256':record['prediction_array_sha256']}.items():
            require(audit[key] == value, 'Decoder binding '+key)
        identities.append((audit['identity']['pid'],audit['identity']['create_time']))
    require(len(identities) == len(set(identities)) == 2, 'Two actual fresh saved decoder processes')
    parent = Path(result_path).parent
    prediction_path = parent/Path(record['prediction']).name
    checkpoint_path = parent/Path(record['checkpoint']).name
    require(sha(prediction_path) == record['prediction_sha256'] and sha(checkpoint_path) == record['checkpoint_sha256'], 'Downloaded model artifacts exact')
    with np.load(prediction_path,allow_pickle=False) as values:
        require(set(values.files) == {'query_ids','prediction'}, 'Predictions contain no test labels')
        ids = values['query_ids'].astype(str)
        mini = values['prediction'].copy()
    require(mini.shape == (322,2) and np.isfinite(mini).all() and (mini > 0).all(), 'Positive dual Mini output')
    require(hash_text_ids(ids.tolist()) == freeze['ordered_test_ids_sha256'], 'Actual current release IDs')
    return freeze,result,record,ids,mini

def fixed_baseline(freeze,ids):
    baseline = freeze['baseline']
    require(baseline['type'] == 'fixed_E235_Iron_output_only_v1'
            and baseline['used_for_training_supervision'] is False, 'Only fixed output-column reuse')
    csv_ref = baseline['csv'];zip_ref = baseline['zip']
    csv_path = Path(csv_ref['path']);zip_path = Path(zip_ref['path'])
    require(sha(csv_path) == csv_ref['sha256'] and sha(zip_path) == zip_ref['sha256'], 'Exact allowed E235 prediction copy')
    with zipfile.ZipFile(zip_path) as archive:
        require(archive.namelist() == ['result.csv'] and archive.read('result.csv') == csv_path.read_bytes(), 'E235 CSV ZIP binding')
    with csv_path.open(encoding='utf-8-sig',newline='') as stream: rows = list(csv.reader(stream))
    require(len(rows) == 323 and rows[0] == HEADER and all(len(row) == 3 for row in rows), 'Closed E235 prediction-only CSV')
    require([row[0] for row in rows[1:]] == ids.tolist(), 'Exact E235/current release ID order')
    iron_text = [row[1] for row in rows[1:]]
    baseline_time_text = [row[2] for row in rows[1:]]
    numeric = np.array([[float(row[1]),float(row[2])] for row in rows[1:]],dtype=np.float64)
    require(numeric.shape == (322,2) and np.isfinite(numeric).all() and (numeric > 0).all(), 'Positive fixed historical predictions')
    receipt_ref = baseline['user_reported_official_receipt']
    require(sha(receipt_ref['path']) == receipt_ref['sha256'], 'Historical user-transcribed receipt exact')
    receipts = read(receipt_ref['path'])
    matching = [r for r in receipts['receipts'] if r['candidate'] == baseline['candidate']
        and r['csv_sha256'] == csv_ref['sha256'] and r['zip_sha256'] == zip_ref['sha256']]
    require(len(matching) == 1 and receipts['original_platform_receipt_independently_fetched'] is False
            and receipts['split'] == 'synthetic_round2_v2', 'Historical reported identity; no source-path traversal')
    comparison_ref = baseline['canonical_Iron_comparison']
    require(sha(comparison_ref['path']) == comparison_ref['sha256'], 'Actual independent canonical-Iron comparison')
    comparison = read(comparison_ref['path'])
    require(comparison['passed'] is True and comparison['canonical_Iron_formatted_10dp_vs_E235_literal_all_exact'] is True
            and comparison['canonical_Iron_formatted_10dp_vs_E235_literal_exact_rows'] == 322
            and comparison['E235_CSV_sha256'] == csv_ref['sha256'] and comparison['E235_ZIP_sha256'] == zip_ref['sha256']
            and comparison['ordered_test_ids_sha256'] == freeze['ordered_test_ids_sha256']
            and comparison['actual_AdamW_updates'] == comparison['actual_backward_calls'] == 0
            and comparison['GPU_context_initialized'] is False, 'One completed zero-update canonical correspondence check')
    question = freeze['pre_feedback_scientific_question']
    require(sha(question['path']) == question['sha256'], 'Question fixed before official feedback')
    return iron_text,baseline_time_text,numeric

def infer_once(freeze_path, result_path, audits, destination):
    offline()
    freeze,result,record,ids,mini = preflight(freeze_path,result_path,audits)
    destination = Path(destination)
    require(destination.is_absolute() and not destination.exists(), 'One new package destination')
    baseline = freeze['baseline']
    iron_text,baseline_time_text,baseline_numeric = fixed_baseline(freeze,ids)
    time_text = [f'{value:.10f}' for value in mini[:,1]]
    require(any(new != old for new,old in zip(time_text,baseline_time_text)), 'Actual new Time CSV values, not a duplicate submission')
    destination.mkdir(parents=True,exist_ok=False)
    csv_path = destination/'result.csv'
    with csv_path.open('x',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream);writer.writerow(HEADER)
        for identifier,iron,time in zip(ids,iron_text,time_text): writer.writerow([identifier,iron,time])
    with csv_path.open(encoding='utf-8',newline='') as stream: final_rows = list(csv.reader(stream))
    require(final_rows[0] == HEADER and len(final_rows) == 323 and [row[0] for row in final_rows[1:]] == ids.tolist(), 'Official closed header and current release IDs')
    require([row[1] for row in final_rows[1:]] == iron_text, 'Every E235 Iron string preserved literally')
    require([row[2] for row in final_rows[1:]] == time_text, 'Only audited new Mini Time values exported')
    written = np.array([[float(row[1]),float(row[2])] for row in final_rows[1:]],dtype=np.float64)
    require(np.isfinite(written).all() and (written > 0).all(), 'Positive final CSV values')
    zip_path = destination/ZIP_NAME
    with zipfile.ZipFile(zip_path,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        # Keep historical fixed ZIP metadata; novelty comes from new Time predictions.
        entry = zipfile.ZipInfo('result.csv',date_time=(2026,10,2,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED
        archive.writestr(entry,csv_path.read_bytes())
    with zipfile.ZipFile(zip_path) as archive:
        require(archive.namelist() == ['result.csv'] and archive.read('result.csv') == csv_path.read_bytes(), 'One exact result.csv in ZIP')
        require(archive.testzip() is None, 'ZIP CRC valid')
    require(sha(csv_path) != baseline['csv']['sha256'] and sha(zip_path) != baseline['zip']['sha256'], 'New prediction bytes, not a renamed or retimestamped E235 ZIP')
    receipt = {'schema':'diagnostic_time_mini_export_inference_v1','process_id':os.getpid(),
        'source_freeze_sha256':sha(freeze_path),'fullfit_result_sha256':sha(result_path),
        'model_prediction_sha256':record['prediction_sha256'],'checkpoint_sha256':record['checkpoint_sha256'],
        'fresh_decoder_audit_sha256':[sha(p) for p in audits],
        'fixed_E235_CSV_sha256':baseline['csv']['sha256'],'fixed_E235_ZIP_sha256':baseline['zip']['sha256'],
        'fixed_Iron_text_sha256':hash_text_ids(iron_text),'fixed_Iron_array_sha256':tree_hash(baseline_numeric[:,0]),
        'new_Time_array_sha256':tree_hash(mini[:,1]),'Iron_E235_literal_exact':True,
        'canonical_Iron_comparison_sha256':baseline['canonical_Iron_comparison']['sha256'],
        'pre_feedback_scientific_question_sha256':freeze['pre_feedback_scientific_question']['sha256'],
        'E235_predictions_used_as_training_supervision':False,'entire_E235_model_source_rebuilt':False,
        'new_Time_CSV_differs_from_E235':True,
        'official_baseline_correspondence':'Exact E235 submitted-copy Iron column only; historical score is user-transcribed, not independently fetched. No inherited candidate score.',
        'csv_sha256':sha(csv_path),'zip_sha256':sha(zip_path),'test_rows':322,
        'test_targets_read':False,'automatic_competition_upload':False,'official_score':None,
        'classification':'single-Time-change diagnostic candidate; no claimed improvement or promotion'}
    write_new(destination/'INFERENCE_RECEIPT.json',receipt)
    return receipt

def main():
    require(Path(sys.executable).resolve() == Path('D:/python/python.exe').resolve(), 'Authorized Dpython only')
    require(sys.flags.utf8_mode and sys.flags.dont_write_bytecode, 'UTF8 and no bytecode')
    parser = argparse.ArgumentParser()
    parser.add_argument('--freeze',required=True);parser.add_argument('--result',required=True)
    parser.add_argument('--decoder-audits',nargs=2,required=True);parser.add_argument('--destination',required=True)
    parser.add_argument('--once',action='store_true')
    args = parser.parse_args()
    first = infer_once(args.freeze,args.result,args.decoder_audits,args.destination)
    if args.once: return
    second_dir = Path(args.destination).parent/'fresh_verification'
    command = [sys.executable,'-X','utf8','-B',str(Path(__file__).resolve()),'--freeze',args.freeze,
        '--result',args.result,'--decoder-audits',*args.decoder_audits,'--destination',str(second_dir),'--once']
    result = subprocess.run(command,stdin=subprocess.DEVNULL,capture_output=True,encoding='utf-8',timeout=1800,check=False)
    require(result.returncode == 0, 'Fresh package interpreter failed: '+result.stderr[-4000:])
    second = read(second_dir/'INFERENCE_RECEIPT.json')
    require(first['process_id'] != second['process_id'] and first['csv_sha256'] == second['csv_sha256']
            and first['zip_sha256'] == second['zip_sha256'] and first['fixed_Iron_text_sha256'] == second['fixed_Iron_text_sha256'], 'Two fresh package processes exact')
    write_new(Path(args.destination).parent/'READY_DIAGNOSTIC.json',{'schema':'diagnostic_time_mini_ready_v1',
        'ready':True,'classification':'diagnostic_only_not_promotion','source_freeze_sha256':sha(args.freeze),
        'actual_new_fullfit_updates':2000,'two_fresh_saved_decoder_audits':True,'two_fresh_final_export_processes':True,
        'fresh_CSV_ZIP_byteexact':True,'new_Time_fixed_E235_Iron_text':True,
        'zip_path':str(Path(args.destination)/ZIP_NAME),'zip_sha256':first['zip_sha256'],
        'result_sha256':first['csv_sha256'],'official_score':None,'official_baseline_correspondence':'Exact E235 fixed Iron column only; no inherited official score',
        'fixed_E235_CSV_sha256':first['fixed_E235_CSV_sha256'],'E235_entire_model_source_rebuilt':False,
        'automatic_competition_upload':False})

if __name__ == '__main__': main()
