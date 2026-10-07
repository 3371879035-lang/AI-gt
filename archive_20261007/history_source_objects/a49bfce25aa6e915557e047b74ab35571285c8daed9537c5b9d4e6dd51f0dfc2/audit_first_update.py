"""Frozen B08 source: exact fit-only Adam first batch/epoch functional audit."""
from pathlib import Path
import copy,hashlib,importlib.util,json,sys,time
import numpy as np
import torch
from threadpoolctl import threadpool_limits
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SOURCE=ROOT/'snapshots/329f8a483b8a54e5fbde';sys.path.insert(0,str(SOURCE))
import common_exp_decoder as module
from warm_scope import load_verified
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2)+'\n','utf-8')
def norm(v):return float(torch.linalg.vector_norm(v))
def vector(grads):return torch.cat([g.reshape(-1) for g in grads])
def cosine(a,b):return float(a@b/max(float(a.norm()*b.norm()),1e-30))
def risk(net,z,t):return (net.forward_features(z)-t).abs().sum()/t.sum()
def functional(net,z,oldlog,oldtime,independent_variance=None):
 with torch.no_grad():
  log=net.logbranches(z);delta=log-oldlog;p=net.forward_features(z);dp=p-oldtime
  branchstd=delta.std(0,unbiased=False);independent=torch.sqrt((net.weight-net.initial_weight).square()@z.var(0,unbiased=False))
  tangent=((oldlog.exp()*net.coefficients)*delta).sum(1)
  return dict(per_branch_mean_delta_logit=delta.mean(0).tolist(),per_branch_std_delta_logit=branchstd.tolist(),per_branch_maxabs_delta_logit=delta.abs().max(0).values.tolist(),
   per_branch_independent_coordinate_std=independent.tolist(),per_branch_covariance_amplification=(branchstd/independent.clamp_min(1e-20)).tolist(),
   Time_function_MAE_vs_initial=float(dp.abs().mean()),Time_function_maxabs_vs_initial=float(dp.abs().max()),Time_function_RMS_vs_initial=float(dp.square().mean().sqrt()),
   linearized_Time_RMS_vs_initial=float(tangent.square().mean().sqrt()),nonlinear_Time_vs_tangent_MAE=float((dp-tangent).abs().mean()))
def run():
 torch.set_num_threads(1);tick=time.monotonic()
 expected='fcfbd9372f02ef97d87c00f70b33ebfb9a0e2317fc76ab47e6e9eee798d31593'
 assert sha(SOURCE/'common_exp_decoder.py')==expected
 with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as d:x=d['X'];y=d['y'];names=d['names'].tolist()
 formal=[]
 for fold in ('dev0','dev1'):
  for arm in ('F0_FrozenFunction','F1_BlockDiagonal','F2_CrossHidden'):
   job='EXP_'+arm+'_'+fold;p=ROOT/'results'/f'{job}.json'
   if not p.exists():continue
   r=json.loads(p.read_text('utf-8'));cp=ROOT/'artifacts'/job/'curves.json';c=json.loads(cp.read_text('utf-8'));sel=c['selection'];ref=c['refit']
   formal.append(dict(job=job,status=r['status'],source_hash=r['source_hash'],result_sha256=sha(p),curves_sha256=sha(cp),
    delta=r['score_delta_vs_same_local_parent'],fit_Time_WMAPE=r['train_metrics']['wmape_time'],query_Time_WMAPE=r['metrics']['wmape_time'],
    selected_epoch=r['selected_settings']['epochs'],attempted_selection_epochs=len(sel),fit_initial=sel[0]['initial_complete13_function_fit_Time_WMAPE'],
    selection_fit_first=sel[0]['fit_physical_Time_WMAPE_objective'],selection_fit_last=sel[-1]['fit_physical_Time_WMAPE_objective'],
    inner_Time_first=sel[0].get('inner_Time_MAE'),inner_Time_last=sel[-1].get('inner_Time_MAE'),refit_fit_initial=ref[0]['initial_complete13_function_fit_Time_WMAPE'],
    refit_fit_first=ref[0]['fit_physical_Time_WMAPE_objective'],refit_fit_last=ref[-1]['fit_physical_Time_WMAPE_objective']))
 rows=[]
 for fold in ('dev0','dev1'):
  mp=ROOT/'data/warm_experts'/fold/'manifest.json';item=json.loads(mp.read_text('utf-8'))['selection'];a=np.asarray(item['fit_idx']);b=np.asarray(item['query_idx'])
  cfg=dict(required_expert_count=13,warm_entries=item['entries'],fit_idx=a.tolist(),query_idx=b.tolist())
  checkpoints,sources,coef,provenance=load_verified(cfg,x[a],x[b],names)
  original=module.CommonExpNet(checkpoints,sources,names,coef,'cross_hidden');inputs=original.inputs(x[a]);basis=module.migrate_basis(original,inputs)
  covariance=None
  for arm in ('block_diagonal','cross_hidden'):
   c={**module.DEFAULTS,'arm':arm};model=module.CommonExpModel(c,names,checkpoints,sources,coef,provenance,basis);net=model.net
   with torch.no_grad():
    z=net.features(inputs).detach();oldlog=net.logbranches(z).detach();oldtime=net.forward_features(z).detach();oldoriginal=module.original_function(net,inputs)
   t=torch.tensor(y[a,1],dtype=torch.float64);initialrisk=float(risk(net,z,t));parameters=[p for p in net.parameters() if p.requires_grad]
   fullgrad=vector(torch.autograd.grad(risk(net,z,t),parameters))
   opt=torch.optim.AdamW(parameters,lr=c['learning_rate'],weight_decay=0.)
   rng=np.random.default_rng(261003);order=rng.permutation(len(a));batches=[];first=None
   for start in range(0,len(a),c['batch_size']):
    ix=order[start:start+c['batch_size']];before_fit=float(risk(net,z,t));before_batch=float(risk(net,z[ix],t[ix]));opt.zero_grad()
    loss=(net.forward_features(z[ix])-t[ix]).abs().mean()/float(t.mean())+c['weight_decay']*net.displacement_penalty()
    loss.backward();rawnorm=norm(vector([p.grad for p in parameters]));torch.nn.utils.clip_grad_norm_(parameters,5.)
    grad=vector([p.grad.clone() for p in parameters]);before=vector([p.detach().clone() for p in parameters]);opt.step();step=vector([p.detach() for p in parameters])-before
    after_fit=float(risk(net,z,t));after_batch=float(risk(net,z[ix],t[ix]));batches.append(dict(batch=len(batches)+1,rows=len(ix),fit_before=before_fit,fit_after=after_fit,batch_before=before_batch,batch_after=after_batch))
    if first is None:
     first=dict(**batches[-1],gradient_norm_before_clip=rawnorm,gradient_norm_after_clip=norm(grad),parameter_step_L2=norm(step),
      parameter_step_maxabs=float(step.abs().max()),step_dot_first_batch_gradient=float(step@grad),step_cosine_with_first_batch_gradient=cosine(step,grad),
      step_dot_initial_full_fit_gradient=float(step@fullgrad),step_cosine_with_initial_full_fit_gradient=cosine(step,fullgrad),
      **functional(net,z,oldlog,oldtime))
   if covariance is None:
    zn=z.numpy()
    with threadpool_limits(limits=1):eigen=np.linalg.eigvalsh(zn@zn.T/len(z))
    eigen=np.maximum(eigen,0);maximum=eigen[-1];positive=eigen[eigen>maximum*1e-8]
    covariance=dict(feature_width=z.shape[1],fit_rows=len(z),rank_upper_bound=min(len(z)-1,z.shape[1]),estimated_rank_at_relative_1e8=len(positive),
     nullity_lower_bound=z.shape[1]-min(len(z)-1,z.shape[1]),largest_eigenvalue=float(maximum),trace=float(eigen.sum()),effective_rank=float(eigen.sum()**2/max(float((eigen**2).sum()),1e-30)),
     top5_fraction_variance=float(eigen[-5:].sum()/eigen.sum()),top20_fraction_variance=float(eigen[-20:].sum()/eigen.sum()),positive_spectrum_condition_at_relative_1e8=float(maximum/positive[0]),
     note='Unregularized2944 feature covariance is singular; finite condition excludes eigenvalues below1e-8 times max. Common covariance only, not full parameter Hessian.')
   rows.append(dict(fold=fold,arm=arm,fit_rows=len(a),fit_idx_sha256=hashlib.sha256(a.astype(np.int64).tobytes()).hexdigest(),
    manifest_sha256=sha(mp),query_targets_used=False,initial_risk=initialrisk,initial_migration_maxabs=float((oldtime-oldoriginal).abs().max()),
    common_hidden_covariance=covariance,first_batch=first,first_epoch=dict(fit_after=float(risk(net,z,t)),**functional(net,z,oldlog,oldtime)),all_batches=batches))
 report=dict(status='DIAGNOSED_PENDING_ROOT_REVIEW_NOT_NEW_FROZEN_RECIPE',source_directory=str(SOURCE),source_sha256=expected,
  immutable_snapshot_sha256='329f8a483b8a54e5fbde8d6fc7e1d5782a075fb207954bf190fed3b317c5bd00',
  formal_results_read_once= formal,actual_first_epoch_fit_only_audits=rows,selection_train_labels_only=True,query_targets_used_for_update_or_diagnostics=False,
  interpretation=['Original function migration is numerically intact before optimization. Large loss jump occurs after real Adam parameter steps, not checkpoint reconstruction.',
   'Adam diagonal parameter scaling ignores full hidden cross-coordinate covariance; many correlated coordinates move together into each logbranch. Compare empirical delta-logit variance with independent-coordinate variance.',
   'A first-order parameter descent direction can increase actual complete absolute risk if the function step is too large. Dot products and physical tangent/actual displacements distinguish direction from nonlinear finite-step overshoot.',
   'Batch gradients can differ from full-fit gradients; full-fit acceptance cannot be inferred from mini-batch descent. Current recipe has no complete-fit acceptance safeguard.',
   'This diagnoses a numerical learning failure. It does not establish cross-hidden generalization benefit; formal results and historical overfit remain negative evidence.'],
  next_mechanism='Full-fit covariance-metric preconditioned risk direction plus actual complete raw-fit-risk Armijo acceptance; same full initialization and block/cross structural controls; no query-based step tuning.',
  seconds=time.monotonic()-tick)
 save(HERE/'ADAM_FIRST_UPDATE_AGGREGATE.json',report)
 print(json.dumps(dict(status=report['status'],formal=[{k:r[k] for k in ('job','delta','fit_Time_WMAPE','selected_epoch')} for r in formal],
  audits=[dict(fold=r['fold'],arm=r['arm'],initial_risk=r['initial_risk'],migration_error=r['initial_migration_maxabs'],first_batch_fit=r['first_batch']['fit_after'],first_epoch_fit=r['first_epoch']['fit_after'],
   branch_std_mean=float(np.mean(r['first_batch']['per_branch_std_delta_logit'])),covariance_amplification_mean=float(np.mean(r['first_batch']['per_branch_covariance_amplification'])),
   step_dot_full_fit_gradient=r['first_batch']['step_dot_initial_full_fit_gradient'],effective_covariance_rank=r['common_hidden_covariance']['effective_rank']) for r in rows],seconds=report['seconds']),indent=2))
if __name__=='__main__':run()
