"""One fresh CPU-only canonical inference, compared with the allowed E235 copy.

No training, GPU context, target labels or other project's files are used.
The E235 predictions are read solely as a fixed export-column reference.
"""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import socket
import sys
import time
import zipfile
import numpy as np

HERE = Path(__file__).resolve().parents[1]
BASE = Path(r'D:\AI+钢铁\research\bold_search_20261002\full_export_v7\builds\magnitude_time4')
E235 = Path(r'D:\AI+钢铁\research\deepseek_five_audit_20261002\e235_artifact\independent_1')
FEATURES = Path(r'D:\AI+钢铁\research\full_export_top5_20261001\data\official_test_features.npz')
CSV_SHA = '0208ac203b37fc23c09905620287097567e9c78e555d4c6b0eb13d61c8c4c52c'
ZIP_SHA = '010e0e6acd4cf612dd646fa9c77d6196f9af3f22444b02a343c8891a15cd4d7a'
IDS_SHA = '1dfcce63f72ad5274e21e0e7c22e71f8dd5dc2d94d861bac2c0b65227735d83c'

def require(value,message):
    if not value: raise AssertionError(message)
def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def denied(*args,**kwargs): raise RuntimeError('Offline/zero-update comparison')

def main():
    require(Path(sys.executable).resolve() == Path('D:/python/python.exe').resolve(), 'Dpython only')
    require(sys.flags.utf8_mode and sys.flags.dont_write_bytecode, 'UTF8/-B')
    socket.create_connection = denied
    socket.socket.connect = denied
    socket.socket.connect_ex = denied
    csv_path = E235/'result.csv'; zip_path = E235/'求放过_bf_tap_predict_round2.zip'
    require(sha(csv_path) == CSV_SHA and sha(zip_path) == ZIP_SHA, 'Exact authorized E235 copy')
    with zipfile.ZipFile(zip_path) as stream:
        require(stream.namelist() == ['result.csv'] and stream.read('result.csv') == csv_path.read_bytes(), 'Exact ZIP CSV')
    with csv_path.open(encoding='utf-8-sig',newline='') as stream: rows = list(csv.reader(stream))
    require(rows[0] == ['sample_id','pred_tap_iron','pred_tap_time_len'] and len(rows) == 323
            and all(len(row) == 3 for row in rows), 'Closed prediction schema')
    ids = [row[0] for row in rows[1:]]
    require(len(set(ids)) == 322 and hashlib.sha256('\n'.join(ids).encode()).hexdigest() == IDS_SHA, 'Current release IDs')
    iron_text = [row[1] for row in rows[1:]]
    iron = np.array([float(value) for value in iron_text],dtype=np.float64)
    require(np.isfinite(iron).all() and (iron > 0).all(), 'Positive fixed Iron outputs')
    require(sha(FEATURES) == 'b6d89dc36c7cde81fcfaf75b27098210b3c3d10714eea6ec06d5e08191b1533b', 'Exact label-free test features')
    with np.load(FEATURES,allow_pickle=False) as values:
        require(set(values.files) == {'X','ids','names'} and values['X'].shape == (322,22), 'No target fields')
        require(values['ids'].astype(str).tolist() == ids, 'Same release/order')
        raw = values['X'].copy(); names = values['names'].astype(str).tolist()
    locks = json.loads((BASE/'LOCKS.json').read_text(encoding='utf-8'))
    runtime_root = BASE/'parent_runtime'; models = BASE/'parent_models'
    for name in ('parent_runtime/SOURCE_MANIFEST.json','parent_models/ARTIFACT_MANIFEST.json','parent_reference.npz'):
        require(sha(BASE/name) == locks[name], 'Canonical lock '+name)
    source_hashes = json.loads((runtime_root/'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    for name,digest in source_hashes.items(): require(sha(runtime_root/name) == digest, 'Canonical source '+name)
    import torch
    import pandas as pd
    torch.set_num_threads(1); torch.set_num_interop_threads(1)
    torch.Tensor.backward = denied
    torch.optim.AdamW.step = denied
    require(not torch.cuda.is_initialized(), 'No CUDA context before inference')
    spec = importlib.util.spec_from_file_location('diagnostic_canonical_runtime',runtime_root/'runtime.py')
    runtime = importlib.util.module_from_spec(spec); spec.loader.exec_module(runtime)
    runtime.verify_models(models)
    frame = pd.DataFrame(raw,columns=names); frame['sample_id'] = ids
    start = time.perf_counter()
    canonical = np.asarray(runtime.predict_frame(frame,models=models),dtype=np.float64)
    elapsed = time.perf_counter()-start
    require(canonical.shape == (322,2) and np.isfinite(canonical).all() and (canonical > 0).all(), 'Positive actual canonical output')
    require(not torch.cuda.is_initialized(), 'No CUDA context after inference')
    with np.load(BASE/'parent_reference.npz',allow_pickle=False) as values:
        require(set(values.files) == {'prediction','query_ids'} and values['query_ids'].astype(str).tolist() == ids, 'Canonical replay reference schema')
        require(np.allclose(canonical,values['prediction'],rtol=0,atol=1e-8), 'Fresh canonical reference consistency')
    strings = [f'{value:.10f}' for value in canonical[:,0]]
    equal_text = [left == right for left,right in zip(strings,iron_text)]
    difference = np.abs(canonical[:,0]-iron)
    result = {
        'schema':'canonical_vs_exact_E235_fixed_Iron_comparison_v1','passed':True,
        'fresh_canonical_CPU_inference_executed':True,'process_id':os.getpid(),
        'python_executable':sys.executable,'torch_version':torch.__version__,'CPU_threads':torch.get_num_threads(),
        'actual_AdamW_updates':0,'actual_backward_calls':0,'GPU_context_initialized':False,
        'query_truth_read':False,'other_project_directory_read':False,
        'E235_CSV':str(csv_path),'E235_CSV_sha256':CSV_SHA,'E235_ZIP_sha256':ZIP_SHA,
        'ordered_test_ids_sha256':IDS_SHA,'test_rows':322,
        'canonical_runtime_manifest_sha256':locks['parent_runtime/SOURCE_MANIFEST.json'],
        'canonical_models_manifest_sha256':locks['parent_models/ARTIFACT_MANIFEST.json'],
        'canonical_runtime_sha256':sha(runtime_root/'runtime.py'),'test_features_sha256':sha(FEATURES),
        'inference_elapsed_seconds':elapsed,
        'canonical_Iron_vs_E235_numeric_max_abs_difference':float(difference.max()),
        'canonical_Iron_vs_E235_numeric_exact_rows':int(np.count_nonzero(canonical[:,0] == iron)),
        'canonical_Iron_formatted_10dp_vs_E235_literal_exact_rows':int(sum(equal_text)),
        'canonical_Iron_formatted_10dp_vs_E235_literal_all_exact':bool(all(equal_text)),
        'fixed_export_column_policy':'Always preserve the exact E235 Iron text. This comparison does not use E235 as a training target.',
        'E235_entire_model_source_rebuilt':False,
        'helper_source_sha256':sha(__file__)}
    target = HERE/'CANONICAL_VS_E235_IRON_COMPARISON.json'
    with target.open('x',encoding='utf-8',newline='\n') as stream:
        stream.write(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps({'comparison':str(target),'sha256':sha(target),'exact_text_rows':sum(equal_text),'max_numeric_difference':float(difference.max()),'actual_updates':0,'actual_backward_calls':0,'GPU_context':False}))

if __name__ == '__main__': main()
