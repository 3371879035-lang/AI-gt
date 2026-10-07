"""Authorized bounded CPU stage smoke; not a research candidate or job queue."""
from pathlib import Path
import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
import numpy as np
import psutil
import warm_full_function as module

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'smoke_artifacts'

def verify():
    with np.load(OUT/'reload_inputs.npz',allow_pickle=False) as z:
        x=z['x'];parent=z['parent'];expected=z['prediction']
    model=module.FullFunctionModel.load(OUT/'smoke_model.pt')
    actual=model.predict(x,parent)
    if not np.array_equal(expected,actual):raise AssertionError('Fresh process output differs')
    (OUT/'FRESH_PROCESS_RELOAD.json').write_text(json.dumps(dict(status='PASS',rows=len(x),prediction_bitwise_equal=True,training_called=False))+'\n','utf-8')
    print('FRESH_PROCESS_RELOAD_PASS')

def run():
    tick=time.monotonic();OUT.mkdir(exist_ok=True)
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as d:x=d['X'];y=d['y'];names=d['names'].tolist()
    with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as p:
        indices={k:p[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
        parents={k:p[k] for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    warm=json.loads((ROOT/'data/warm_experts/dev0/manifest.json').read_text('utf-8'))
    worker_spec=importlib.util.spec_from_file_location('bounded_smoke_worker',ROOT/'worker_template.py')
    worker=importlib.util.module_from_spec(worker_spec);worker_spec.loader.exec_module(worker)
    config=dict(arm='message_time',required_expert_count=13,max_epochs=2,patience=2)
    rss_start=psutil.Process().memory_info().rss
    def callback():
        if time.monotonic()-tick>52:raise TimeoutError('Bounded smoke time cap reached')
        if (ROOT/'STOP').exists():raise RuntimeError('Session stop')
    selected,final=worker.learning_calls(module,config,x,y,parents,names,indices,261003,warm,callback)
    outer=indices['valid_idx'];pred=final['prediction'];path=OUT/'smoke_model.pt';final['model'].save(path)
    np.savez_compressed(OUT/'reload_inputs.npz',x=x[outer],parent=parents['valid_pred'],prediction=pred)
    subprocess.run([sys.executable,'-X','utf8','-B',str(Path(__file__)), '--verify'],check=True,timeout=10)
    report=dict(status='PASS',actual_training_is_bounded_smoke_not_formal_research=True,
      official_fit_rows= len(indices['train_idx']),inner_epochs=2,
      selected_epochs=selected['selected_settings']['epochs'],refit_epochs=final['selected_settings']['epochs'],
      fit_predict_protocol='actual worker.learning_calls, selection_y XOR selected_settings',
      cold_process_bitwise_reload=True,seconds=time.monotonic()-tick,
      RSS_end_mb=psutil.Process().memory_info().rss/2**20,RSS_start_mb=rss_start/2**20,
      peak_RSS_not_measured=True,source_sha256=hashlib.sha256((HERE/'warm_full_function.py').read_bytes()).hexdigest(),
      model_common_sha256=hashlib.sha256((HERE/'model_common.py').read_bytes()).hexdigest(),
      model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
      reused_dev_smoke_not_independent_validation=True,
      prediction_positive_finite=bool(np.isfinite(pred).all() and (pred>0).all()),
      parent_Iron_bitwise_equal=bool(np.array_equal(pred[:,0],parents['valid_pred'][:,0])),
      curves=dict(selection=selected['curves'],refit=final['curves']),
      chosen_diagnostics=final['diagnostics'])
    (HERE/'STAGE_SMOKE_REPORT.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n','utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('curves','chosen_diagnostics')},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true')
    verify() if parser.parse_args().verify else run()
