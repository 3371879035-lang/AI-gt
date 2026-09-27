"""Reconstruct sequential prediction-component diagnostics from realized r05 dev jobs."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
HERE=Path(__file__).resolve().parent;WORK=HERE.parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(WORK/'v20y_final_20260926'));import core
FOLDS=['dev0','dev1','dev2'];SEEDS=[260927,260928]
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def metric_delta(y,p,b):return float(50*(np.abs(y-b)-np.abs(y-p)).sum()/y.sum())
data=core.read_train(WORK/'v20y_final_20260926/data');all_y=[];parts={};folds=[];curves=[];input_hashes={}
base=WORK/'structural_dream_20260927_r05_objective'
for fold in FOLDS:
 p=read(base/'runs'/fold/'PROTOCOL.json');va=p['fold']['valid'];y=data.iloc[va].tap_time_len.to_numpy(float);all_y.append(y)
 with np.load(p['fold']['path'])as z:mdv=z['pred'][:,1]
 fm={}
 for kind in ['reset_joint','carry_joint','carry_slow_main']:
  predictions={key:[]for key in ['raw','main_eval_predictions','final_main_eval_predictions']}
  for seed in SEEDS:
   prefix=base/'runs'/fold/'jobs'/f'O_{kind}_s{seed}';r=read(prefix/'result.json');m=r['learner'];i=m['inner'];d=r['active_target_diagnostics']
   sha=hashlib.sha256((prefix/'prediction.npz').read_bytes()).hexdigest();assert sha==r['prediction_sha256'];input_hashes[str((prefix/'prediction.npz').relative_to(ROOT))]=sha
   with np.load(prefix/'prediction.npz')as z:
    assert z['valid'].tolist()==va and z['train'].tolist()==p['fold']['train']
    for key in predictions:predictions[key].append(z[key][:,1].copy())
   curves.append(dict(fold=fold,kind=kind,seed=seed,selected_epoch=m['post_warmup_epochs'],main_parameter_relative_drift=m['main_parameter_relative_drift_l2'],main_eval_prediction_drift_mae=m['main_eval_prediction_drift_mae'][1],train_wmape=d['training_wmape'],outer_wmape=d['evaluation_wmape'],inner_first=i['curve'][0]['inner_stop_normalized_mae'],inner_best=i['best_inner_stop_normalized_mae'],inner_last=i['curve'][-1]['inner_stop_normalized_mae'],optimizer_transition=m['optimizer_transition'],warmup_moments_sha=m['warmup_main_adam_state_sha256'],joint_initial_moments_sha=m['initial_joint_main_adam_state_sha256']))
  means={key:.5*mdv+.5*np.mean(a,axis=0)for key,a in predictions.items()}
  for key,a in means.items():parts.setdefault(kind,{}).setdefault(key,[]).append(a)
  fm[kind]=dict(main_drift_score_delta=metric_delta(y,means['final_main_eval_predictions'],means['main_eval_predictions']),attention_given_final_main_score_delta=metric_delta(y,means['raw'],means['final_main_eval_predictions']),total_post_warmup_score_delta=metric_delta(y,means['raw'],means['main_eval_predictions']))
 folds.append(dict(fold=fold,components=fm))
y=np.concatenate(all_y);pooled={}
for kind,arrays in parts.items():
 a={key:np.concatenate(v)for key,v in arrays.items()}
 pooled[kind]=dict(main_drift_score_delta=metric_delta(y,a['final_main_eval_predictions'],a['main_eval_predictions']),attention_given_final_main_score_delta=metric_delta(y,a['raw'],a['final_main_eval_predictions']),total_post_warmup_score_delta=metric_delta(y,a['raw'],a['main_eval_predictions']),mean_final_main_change=float(np.abs(a['final_main_eval_predictions']-a['main_eval_predictions']).mean()),mean_attention_change=float(np.abs(a['raw']-a['final_main_eval_predictions']).mean()))
 assert abs(pooled[kind]['total_post_warmup_score_delta']-pooled[kind]['main_drift_score_delta']-pooled[kind]['attention_given_final_main_score_delta'])<1e-10
out=dict(pooled=pooled,folds=folds,curves=curves,input_hashes=input_hashes,caveat='Sequential prediction decomposition on reused dev rows; not causal ablation because main and Attention were jointly trained. All metrics use fixed half-MDV2 deployment.')
(HERE/'OBJECTIVE_COMPONENTS.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf-8');print(json.dumps(pooled,indent=2))
