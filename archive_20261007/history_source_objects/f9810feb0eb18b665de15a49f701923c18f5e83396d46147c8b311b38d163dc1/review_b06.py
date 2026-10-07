"""Read complete B06 evidence; fit-only function diagnostics, no query targets."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
from common_hidden_decoder import DecoderNet,build_basis,warm_readout
from warm_scope import load_verified
from model_common import threads

HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def wm(y,p):return float(np.abs(y-p).sum()/np.abs(y).sum())
def run():
 threads();tick=time.monotonic();rows=[]
 for fold in ('dev0','dev1'):
  for arm in ('E0_ScalarInformation','E1_FrozenCommonHidden','E2_JointCommonHidden'):
   identity='DEC_'+arm+'_'+fold;rp=ROOT/'results'/f'{identity}.json';cp=ROOT/'artifacts'/identity/'curves.json'
   r=json.loads(rp.read_text('utf-8'));c=json.loads(cp.read_text('utf-8'));s=c['selection'];f=c['refit']
   rows.append(dict(job=identity,result_sha256=sha(rp),curves_sha256=sha(cp),source_hash=r['source_hash'],
    delta=r['score_delta_vs_same_local_parent'],fit_Time_WMAPE=r['train_metrics']['wmape_time'],query_Time_WMAPE=r['metrics']['wmape_time'],
    selected_epoch=r['selected_settings']['epochs'],selection_epochs=len(s),refit_epochs=len(f),
    selection_first=s[0]['inner_Time_MAE'],selection_last=s[-1]['inner_Time_MAE'],selection_best=min(v['inner_Time_MAE'] for v in s),
    selection_fit_first=s[0]['fit_physical_Time_WMAPE_objective'],selection_fit_last=s[-1]['fit_physical_Time_WMAPE_objective'],
    refit_fit_first=f[0]['fit_physical_Time_WMAPE_objective'],refit_fit_last=f[-1]['fit_physical_Time_WMAPE_objective'],
    warm_objective_first=f[0]['fit_only_warm_readout'][0]['objective_before'],warm_objective_last=f[0]['fit_only_warm_readout'][-1]['objective_after'],
    floor_count=f[-1]['chosen_decoder_diagnostics']['positive_floor_count']))
 with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as d:x=d['X'];y=d['y'];names=d['names'].tolist()
 diagnostics=[]
 for fold in ('dev0','dev1'):
  stage=json.loads((ROOT/'data/warm_experts'/fold/'manifest.json').read_text('utf-8'))['selection'];a=np.asarray(stage['fit_idx']);b=np.asarray(stage['query_idx'])
  config=dict(required_expert_count=13,warm_entries=stage['entries'],fit_idx=a.tolist(),query_idx=b.tolist())
  checkpoints,sources,coef,_=load_verified(config,x[a],x[b],names)
  net=DecoderNet(checkpoints,sources,names,'frozen_hidden');net.eval();inputs=net.inputs(x[a]);truth=y[a,1]
  with torch.no_grad():
   groups=net.raw_groups(inputs);old_logits=np.concatenate([(e.log_center+e.median_head(h.reshape(len(a),*e.backbone(q).shape[1:]))).numpy() for e,h,q in zip(net.experts,groups,inputs)],1)
   original=np.concatenate([e(q).numpy().reshape(len(a),-1)[:,[1 if e(q).ndim==3 else 0]] for e,q in zip(net.experts,inputs)],1)@coef
  center=np.median(truth);scale=truth.std()
  with threadpool_limits(limits=1):
   basis,features=build_basis(net,inputs,(truth-center)/scale,8,261003)
   beta,trace=warm_readout(features,(truth-center)/scale,8)
   # Reconstruct original log branches on the same compressed feature space.
   # Targets are own frozen fit logits; no inner or outer query labels enter.
   reconstructed=[];log_mae=[];axis_loss=[]
   for g,c,s,p,old in zip(groups,basis['group_center'],basis['group_scale'],basis['projection'],old_logits.T):
    z=np.clip((g.numpy()-c)/s,-8,8);part=z@p;design=np.c_[np.ones(len(a)),part]
    rb=np.linalg.lstsq(design,old,rcond=1e-7)[0];pred=design@rb
    log_mae.append(float(abs(pred-old).mean()));reconstructed.append(pred)
    axis_loss.append(float(np.linalg.norm(z-z@p@p.T)**2/max(np.linalg.norm(z)**2,1e-12)))
   projected_exp=np.exp(np.clip(np.stack(reconstructed,1),-25,25))@coef
  physical=center+scale*(np.c_[np.ones(len(a)),features]@beta)
  diagnostics.append(dict(fold=fold,stage='selection_train_only',fit_rows=len(a),labels_used_idx=a.tolist(),query_labels_used=False,
    original13_complete_function_fit_WMAPE=wm(truth,original),compressed_physical_LAD_fit_WMAPE=wm(truth,physical),
    compressed_exp_logit_reconstruction_fit_WMAPE=wm(truth,projected_exp),
    compressed_exp_function_MAE_vs_original=float(abs(projected_exp-original).mean()),
    per_expert_logit_MAE=log_mae,per_expert_standardized_hidden_energy_discarded=axis_loss,
    note='Compression loss diagnostic is reconstruction of frozen fit logits; compressed exp and physical LAD fit different targets, not an isolated generalization ablation.'))
 report=dict(status='REJECT_B06_SOURCE_RECIPE_NO_PARAMETER_SCAN',jobs=rows,fit_only_function_diagnostics=diagnostics,
  evidence=dict(source_snapshot='360a9d4e0be9d634d039',module_sha256=sha(HERE/'common_hidden_decoder.py'),full_results_count=6),
  causal_conclusions=[
   'All six jobs complete; hidden arms are weaker on fit and query. Primary failure is function class/representation/optimization recipe, not only outer overfit.',
   'E0 retains original exp-processed scalar information; E1 removes exp mixture and learned expert log directions while imposing one new physical linear decoder.',
   'The protected axis is ridge on standardized Time truth, not protection of the original log prediction function. Rank8 residual axes prioritize hidden variance, not risk-critical low-variance directions.',
   'Clipping standardized hidden coordinates also changes the function class. Head deletion, compression, clipping, physical-linear output and regularization changed together; six arms cannot assign an exclusive causal share.',
   'LAD warmstart descends its smoothed standardized-risk plus ridge objective. This is not exactly raw physical L1; objective progress does not prove reproduction of old nonlinear function.',
   'Frozen E1 stays near its initialized fit plateau; joint E2 does not repair the lost representation and is worse than frozen on both folds. No evidence supports continuing this recipe or optimizing bodies next.',
   'Iron equals same W07 parent; deltas are solely Time. Reused historical dev folds remain LOCAL ONLY.'
  ],next_boundary='Function-preserving common multi-exponential decoder with full hidden cross-branch connectivity; bodies frozen in every proposed arm.',
  scientific_completion=False,seconds=time.monotonic()-tick)
 (HERE/'B06_CAUSAL_REVIEW.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
 print(json.dumps(dict(status=report['status'],jobs=[{k:r[k] for k in ('job','delta','fit_Time_WMAPE','selected_epoch','selection_epochs','refit_fit_first','refit_fit_last')} for r in rows],fit_diagnostics=[{k:r[k] for k in ('fold','original13_complete_function_fit_WMAPE','compressed_physical_LAD_fit_WMAPE','compressed_exp_logit_reconstruction_fit_WMAPE','compressed_exp_function_MAE_vs_original')} for r in diagnostics],seconds=report['seconds']),indent=2))
if __name__=='__main__':run()
