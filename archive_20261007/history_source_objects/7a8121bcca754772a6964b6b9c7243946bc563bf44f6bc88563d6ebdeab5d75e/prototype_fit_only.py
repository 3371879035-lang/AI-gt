"""Two numerical learning steps per fixed arm, selection-train only."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
import torch
from fit_metric_update import FitCovarianceMetric,full_fit_update,raw_risk
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];SOURCE=ROOT/'snapshots/329f8a483b8a54e5fbde';sys.path.insert(0,str(SOURCE))
import common_exp_decoder as original
from warm_scope import load_verified
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def run():
 torch.set_num_threads(1);tick=time.monotonic()
 with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as d:x=d['X'];y=d['y'];names=d['names'].tolist()
 rows=[]
 for fold in ('dev0','dev1'):
  path=ROOT/'data/warm_experts'/fold/'manifest.json';item=json.loads(path.read_text('utf-8'))['selection'];a=np.asarray(item['fit_idx']);b=np.asarray(item['query_idx'])
  cfg=dict(required_expert_count=13,warm_entries=item['entries'],fit_idx=a.tolist(),query_idx=b.tolist())
  checkpoints,sources,coef,provenance=load_verified(cfg,x[a],x[b],names)
  net=original.CommonExpNet(checkpoints,sources,names,coef,'cross_hidden');basis=original.migrate_basis(net,net.inputs(x[a]))
  for arm,identity in [('block_diagonal',False),('cross_hidden',True),('cross_hidden',False)]:
   name=arm+('_identity_accept' if identity else '_covariance_accept')
   model=original.CommonExpModel({**original.DEFAULTS,'arm':arm},names,checkpoints,sources,coef,provenance,basis);net=model.net
   with torch.no_grad():z=net.features(net.inputs(x[a])).detach();old=net.forward_features(z).detach();oldlog=net.logbranches(z).detach()
   truth=torch.tensor(y[a,1],dtype=torch.float64);metric=FitCovarianceMetric(z.numpy(),net.train_mask.numpy(),identity=identity);initial=float(raw_risk(net,z,truth).detach())
   steps=[]
   for iteration in range(1,3):
    report=full_fit_update(net,z,truth,metric)
    with torch.no_grad():
     delta=net.forward_features(z)-old;dlog=net.logbranches(z)-oldlog
    report.update(iteration=iteration,Time_MAE_vs_original_function=float(delta.abs().mean()),
     branch_delta_logit_std=dlog.std(0,unbiased=False).tolist(),body_gradients_present=any(p.grad is not None for e in net.experts for p in e.parameters()))
    assert report['accepted'] and report['actual_parameter_movement_L2']>0 and report['raw_fit_after']<=report['raw_fit_before']+1e-13
    assert not report['body_gradients_present'];steps.append(report)
   rows.append(dict(fold=fold,arm=name,fit_rows=len(a),only_selection_train_labels=True,query_labels_used=False,
    initial_fit_Time_WMAPE=initial,steps=steps,stored_expert_count=13,full19_W07=False,hidden_width=z.shape[1],
    expected_fit_only_not_generalization=True,manifest_sha256=sha(path)))
 evidence=[]
 paths=[(ROOT.parent/'20261002_until22/warm_convex_readout.py','Already used convex memberwise physical LAD/ADMM; not full shared exponential decoder metric.'),
  (HERE.parent/'child/pressure_lad_child.py','Already used IRLS/backtracking on a convex low-dimensional physical model; acceptance is not globally new.'),
  (HERE.parent/'decoder/common_hidden_decoder.py','Already used fit-protected PCA compression and ridge/LAD warmstart; does not preserve complete initial exp function or its full-feature covariance geometry.'),
  (SOURCE/'common_exp_decoder.py','B08 fixed Adam diagonal parameter scaling; current prototype changes fit learning geometry and acceptance, keeping same full init and frozen bodies.')]
 for path,difference in paths:
  lines=path.read_text('utf-8-sig').splitlines();markers=[dict(line=i,text=line) for i,line in enumerate(lines,1) if any(s in line for s in ('np.linalg.solve','AdamW','objective_before','after<=before','solve_head','def irls_update'))]
  evidence.append(dict(path=str(path),sha256=sha(path),actual_numerical_coverage=difference,markers=markers))
 report=dict(status='FIT_ONLY_NUMERICAL_PROTOTYPE_PASS_PENDING_ROOT_REVIEW_NOT_WORKER_MODEL',prototype_source_sha256=sha(HERE/'fit_metric_update.py'),
  inherited_immutable_source_sha256=sha(SOURCE/'common_exp_decoder.py'),inherited_snapshot='329f8a483b8a54e5fbde8d6fc7e1d5782a075fb207954bf190fed3b317c5bd00',
  actual_fit_only_two_step_controls=rows,history_coverage=evidence,
  mechanism='Full-fit gradient of actual complete Time absolute risk plus same decoder displacement regularization. Precondition per allowed branch by inverse(I+current-fit A.T A/n), using exact primal/dual Cholesky without dropping axes. Backtracking accepts only if actual raw complete-fit risk does not increase AND objective satisfies Armijo. Initial trial1, halving depends solely current-fit risks.',
  controls=['Existing B08 Adam formal results are the failure reference, not a retuned run.','Cross identity metric + same full-fit acceptance isolates full-fit acceptance/batching from covariance metric.','Cross covariance metric + same acceptance vs block covariance metric preserves structural connectivity contrast.'],
  honest_limits=['This is a two-step numerical functional diagnosis, not formal pilot, train/refit protocol verification or generalization evidence.','Full fit acceptance prevents the demonstrated numerical loss jump but can still fit noise and fail query generalization.','Dense common cross paths still have38272 weights; no claim that resolving overshoot establishes they should beat frozen13 or full19W07.','Covariance regularization I is a declared fixed positive-definite metric, not a query-selected learning rate or rank cutoff.','Line search and covariance preconditioning are known numerical methods; only this exact fit-safe complete nonlinear decoder combination is new relative to reviewed project sources.'],
  runtime_dependencies=['numpy','torch','scipy','threadpoolctl'],source_files={n:sha(HERE/n) for n in ('fit_metric_update.py','audit_first_update.py','prototype_fit_only.py','test_fit_metric_update.py')},
  seconds=time.monotonic()-tick,formal_training_started=False,daemon_started=False)
 (HERE/'FIT_METRIC_PROTOTYPE_AGGREGATE.json').write_text(json.dumps(report,indent=2)+'\n','utf-8')
 print(json.dumps(dict(status=report['status'],source_sha256=report['prototype_source_sha256'],controls=[dict(fold=r['fold'],arm=r['arm'],initial=r['initial_fit_Time_WMAPE'],steps=[dict(risk=s['raw_fit_after'],fraction=s['fraction'],trials=len(s['trials']),movement=s['actual_parameter_movement_L2']) for s in r['steps']]) for r in rows],seconds=report['seconds']),indent=2))
if __name__=='__main__':run()
