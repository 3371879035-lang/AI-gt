"""Fresh canonical Iron + audited new Mini Time. Never reads scoring labels."""
import argparse
import csv
import importlib.util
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

def infer_once(freeze_path, result_path, audits, destination):
    offline()
    freeze,result,record,ids,mini = preflight(freeze_path,result_path,audits)
    destination = Path(destination)
    require(destination.is_absolute() and not destination.exists(), 'One new package destination')
    baseline = freeze['baseline']
    runtime_root = Path(baseline['runtime_root'])
    models = Path(baseline['models'])
    require(sha(runtime_root/'SOURCE_MANIFEST.json') == baseline['runtime_manifest_sha256'], 'Historical runtime manifest')
    for name,digest in read(runtime_root/'SOURCE_MANIFEST.json').items():
        require(sha(runtime_root/name) == digest, 'Frozen canonical source '+name)
    require(sha(models/'ARTIFACT_MANIFEST.json') == baseline['model_manifest_sha256'], 'Historical model manifest')
    for name,digest in read(models/'ARTIFACT_MANIFEST.json')['models'].items():
        require(sha(models/name) == digest, 'Frozen canonical fitted artifact '+name)
    data = freeze['test_features']
    require(sha(data['path']) == data['sha256'], 'Label-free release test features')
    with np.load(data['path'],allow_pickle=False) as values:
        require(set(values.files) == {'X','ids','names'}, 'No test targets physically allowed')
        raw = values['X'].copy(); names = values['names'].astype(str).tolist()
        require(np.array_equal(values['ids'].astype(str),ids), 'Exact test ID order')
    import pandas as pd
    import torch
    torch.set_num_threads(1)
    spec = importlib.util.spec_from_file_location('diagnostic_canonical_runtime',runtime_root/'runtime.py')
    runtime = importlib.util.module_from_spec(spec);spec.loader.exec_module(runtime)
    runtime.verify_models(models)
    frame = pd.DataFrame(raw,columns=names);frame['sample_id'] = ids
    canonical = np.asarray(runtime.predict_frame(frame,models=models),dtype=np.float64)
    require(canonical.shape == (322,2) and np.isfinite(canonical).all() and (canonical > 0).all(), 'Actual positive canonical predictions')
    reference = baseline['reference']
    require(sha(reference['path']) == reference['sha256'], 'Historical label-free replay reference')
    with np.load(reference['path'],allow_pickle=False) as values:
        require(set(values.files) == {'prediction','query_ids'} and np.array_equal(values['query_ids'].astype(str),ids), 'Historical reference IDs/schema')
        require(np.allclose(canonical,values['prediction'],rtol=0,atol=1e-8), 'Fresh actual canonical model replay')
    candidate = canonical.copy();candidate[:,1] = mini[:,1]
    require(np.array_equal(candidate[:,0],canonical[:,0]), 'Iron is literally fixed canonical output')
    require(bool(np.any(candidate[:,1] != canonical[:,1])), 'Actual new Time output, not repackaged baseline')
    destination.mkdir(parents=True,exist_ok=False)
    csv_path = destination/'result.csv'
    with csv_path.open('x',encoding='utf-8',newline='') as stream:
        writer = csv.writer(stream);writer.writerow(HEADER)
        for identifier,row in zip(ids,candidate): writer.writerow([identifier,f'{row[0]:.10f}',f'{row[1]:.10f}'])
    zip_path = destination/ZIP_NAME
    with zipfile.ZipFile(zip_path,'x',compression=zipfile.ZIP_DEFLATED) as archive:
        # Keep historical fixed ZIP metadata; novelty comes from new Time predictions.
        entry = zipfile.ZipInfo('result.csv',date_time=(2026,10,2,0,0,0));entry.compress_type=zipfile.ZIP_DEFLATED
        archive.writestr(entry,csv_path.read_bytes())
    with zipfile.ZipFile(zip_path) as archive:
        require(archive.namelist() == ['result.csv'] and archive.read('result.csv') == csv_path.read_bytes(), 'One exact result.csv in ZIP')
    receipt = {'schema':'diagnostic_time_mini_export_inference_v1','process_id':os.getpid(),
        'source_freeze_sha256':sha(freeze_path),'fullfit_result_sha256':sha(result_path),
        'model_prediction_sha256':record['prediction_sha256'],'checkpoint_sha256':record['checkpoint_sha256'],
        'fresh_decoder_audit_sha256':[sha(p) for p in audits],
        'canonical_model_manifest_sha256':baseline['model_manifest_sha256'],
        'fresh_canonical_dual_array_sha256':tree_hash(canonical),'fixed_Iron_array_sha256':tree_hash(canonical[:,0]),
        'new_Time_array_sha256':tree_hash(mini[:,1]),'Iron_canonical_literal_exact':True,
        'actual_fresh_canonical_model_inference':True,'new_Time_differs_from_canonical':True,
        'official_baseline_correspondence':'unknown; current parent artifact differs from W07 manifest; no inherited official score',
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
            and first['zip_sha256'] == second['zip_sha256'] and first['fixed_Iron_array_sha256'] == second['fixed_Iron_array_sha256'], 'Two fresh package processes exact')
    write_new(Path(args.destination).parent/'READY_DIAGNOSTIC.json',{'schema':'diagnostic_time_mini_ready_v1',
        'ready':True,'classification':'diagnostic_only_not_promotion','source_freeze_sha256':sha(args.freeze),
        'actual_new_fullfit_updates':2000,'two_fresh_saved_decoder_audits':True,'two_fresh_actual_parent_inferences':True,
        'fresh_CSV_ZIP_byteexact':True,'new_Time_fixed_canonical_Iron':True,
        'zip_path':str(Path(args.destination)/ZIP_NAME),'zip_sha256':first['zip_sha256'],
        'result_sha256':first['csv_sha256'],'official_score':None,'official_baseline_correspondence':'unknown',
        'automatic_competition_upload':False})

if __name__ == '__main__': main()
