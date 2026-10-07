"""Bounded actual worker smoke; no daemon or formal result registration."""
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
import common_hidden_decoder as module

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=HERE/'smoke_artifacts'

def verify():
    z=np.load(OUT/'reload_inputs.npz',allow_pickle=False)
    model=module.CompleteDecoderModel.load(OUT/'smoke_model.pt')
    if not np.array_equal(z['prediction'],model.predict(z['x'],z['parent'])):raise AssertionError('Fresh process prediction differs')
    (OUT/'FRESH_PROCESS_RELOAD.json').write_text(json.dumps(dict(status='PASS',prediction_bitwise_equal=True,rows=len(z['x']),training_called=False))+'\n','utf-8')
    print('FRESH_PROCESS_RELOAD_PASS')

def run():
    tick=time.monotonic();OUT.mkdir(exist_ok=True)
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as d:x=d['X'];y=d['y'];names=d['names'].tolist()
    with np.load(ROOT/'data/parents_w07/dev0/predictions.npz',allow_pickle=False) as p:
        indices={k:p[k] for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')}
        parents={k:p[k] for k in ('selection_train_oof','selection_valid_pred','train_oof','valid_pred')}
    warm=json.loads((ROOT/'data/warm_experts/dev0/manifest.json').read_text('utf-8'))
    spec=importlib.util.spec_from_file_location('bounded_decoder_worker',ROOT/'worker_template.py')
    worker=importlib.util.module_from_spec(spec);spec.loader.exec_module(worker)
    rss_start=psutil.Process().memory_info().rss
    def callback():
        if time.monotonic()-tick>52:raise TimeoutError('Bounded decoder smoke reached52sec')
        if (ROOT/'STOP').exists():raise RuntimeError('Session stop')
    config=dict(arm='joint_hidden',required_expert_count=13,max_epochs=2,patience=2)
    selected,final=worker.learning_calls(module,config,x,y,parents,names,indices,261003,warm,callback)
    outer=indices['valid_idx'];pred=final['prediction'];final['model'].save(OUT/'smoke_model.pt')
    np.savez_compressed(OUT/'reload_inputs.npz',x=x[outer],parent=parents['valid_pred'],prediction=pred)
    subprocess.run([sys.executable,'-X','utf8','-B',str(Path(__file__)),'--verify'],check=True,timeout=10)
    report=dict(status='PASS',bounded_official_stage_smoke_not_formal_research=True,
      actual_worker_learning_calls=True,selection_y_xor_selected_settings=True,
      all13hidden_protection_axes_use_selection_train_only=True,
      selection_fit_rows=len(indices['selection_train_idx']),inner_selection_rows=len(indices['selection_valid_idx']),
      refit_rows=len(indices['train_idx']),outer_query_rows=len(outer),
      inner_epoch_budget=2,selected_epochs=selected['selected_settings']['epochs'],
      refit_epochs=final['selected_settings']['epochs'],cold_process_bitwise_reload=True,
      positive_finite=bool(np.isfinite(pred).all() and (pred>0).all()),
      parent_Iron_bitwise_equal=bool(np.array_equal(pred[:,0],parents['valid_pred'][:,0])),
      decoder_width=final['diagnostics']['decoder_width'],
      fit_positive_floor_count=final['diagnostics']['positive_floor_count'],
      RSS_end_mb=psutil.Process().memory_info().rss/2**20,RSS_start_mb=rss_start/2**20,
      peak_RSS_not_measured=True,seconds=time.monotonic()-tick,
      source_sha256=hashlib.sha256((HERE/'common_hidden_decoder.py').read_bytes()).hexdigest(),
      source_files={name:hashlib.sha256((HERE/name).read_bytes()).hexdigest() for name in ('common_hidden_decoder.py','warm_scope.py','model_common.py')},
      model_sha256=hashlib.sha256((OUT/'smoke_model.pt').read_bytes()).hexdigest(),
      curves=dict(selection=selected['curves'],refit=final['curves']),diagnostics=final['diagnostics'],
      reused_dev_not_independent_confirmation=True)
    (HERE/'LIVE_TRAINING_SMOKE.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('curves','diagnostics')},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--verify',action='store_true')
    verify() if parser.parse_args().verify else run()
