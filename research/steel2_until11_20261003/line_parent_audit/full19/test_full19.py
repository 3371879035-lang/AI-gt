import pathlib,json,sys,subprocess
import numpy as np
O=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(O));import full19_decoder as f
with np.load(O/'data/dataset.npz') as z:X=z['X'];names=z['names'].tolist()
report=[]
for fold in ['dev0','dev1']:
 w=json.loads((O/f'data/warm_experts/{fold}/manifest.json').read_text())
 with np.load(O/f'data/parents_w07/{fold}/predictions.npz') as parent:
  for stage,key in [('selection','selection_valid_pred'),('refit','valid_pred')]:
   a=w[stage];cfg=dict(arm='frozen_function',fit_idx=a['fit_idx'],query_idx=a['query_idx']);b,ck,sources,coefs=f.load_stage(cfg,X[a['fit_idx']],X[a['query_idx']],names);init=f.Decoder(ck,sources,names,coefs,'frozen_function');basis=f.migrate_basis(init,init.inputs(X[a['fit_idx']]));m=f.Full19Model(dict(arm='frozen_function'),names,b,ck,sources,coefs,basis);pred=m.predict(X[a['query_idx']]);delta=abs(pred-parent[key]);assert delta.max()<1e-3
   assert np.array_equal(pred,m.predict(X[a['query_idx']],np.zeros_like(pred)))
   path=O/'artifacts'/f'test_{fold}_{stage}.pt';path.parent.mkdir(exist_ok=True);m.save(path);q=O/'artifacts'/f'cold_{fold}_{stage}.npy'
   subprocess.run([r'D:\python\python.exe','-X','utf8','-B',str(O/'test_cold_load.py'),str(path),fold,stage,str(q)],check=True)
   cold=np.load(q);print('cold comparison',fold,stage,float(abs(pred-cold).max()),flush=True);assert np.allclose(pred,cold,rtol=0,atol=1e-8)
   # Changed X is evaluated as features, never row lookup; same sample IDs absent.
   altered=X[a['query_idx']][:4].copy();altered[:,names.index('coal_rate')]+=1.;assert not np.array_equal(pred[:4,1],m.predict(altered)[:,1])
   report.append(dict(fold=fold,stage=stage,query_rows=len(pred),max_absolute_delta_by_target=delta.max(0).tolist(),cold_load_bitwise_equal=bool(np.array_equal(pred,cold)),cold_load_max_abs=float(abs(pred-cold).max()),cold_load_absolute_tolerance=1e-8,parent_independent=True,changed_X_changes_prediction=True,hidden_width=int(m.net.weight.shape[1]),member_count=19))
smoke=[]
for arm in f.ARMS:
 r=json.loads((O/f'results/bounded_{arm}.json').read_text());c=json.loads(pathlib.Path(r['curves_path']).read_text())
 for stage in ['selection','refit']:
  for row in c[stage]:
   u=row.get('update')
   if u and u.get('accepted'):assert u['raw_fit_after']<=u['raw_fit_before']+1e-13 and u['actual_parameter_movement_L2']>0
 smoke.append(dict(arm=arm,selected_epochs=r['selected_settings']['epochs'],seconds=r['seconds'],local_smoke_delta_only=r['score_delta_vs_same_local_parent'],initial_selection_fit_risk=c['selection_diagnostics']['initial_full19_fit_Time_WMAPE'],initial_refit_fit_risk=c['refit_diagnostics']['initial_full19_fit_Time_WMAPE'],curves=c))
summary=dict(status='ENGINEERING_PASS_PENDING_ROOT_REVIEW_NOT_FORMAL_QUEUE',tests=report,worker_bounded_smokes=smoke,scope='Fit-only L1 covariance direction plus raw-risk acceptance; inner selection includes epoch0; fresh stage basis/metric. No Adam, no grid. Exact fixed baseline predicts arbitrary X using copied bound models. calibration trace reused not recomputed.',source_hashes={n:f.sha(O/n) for n in ['full19_decoder.py','common_exp_decoder.py','fit_metric_update.py','bindings.json','worker_template.py','test_full19.py','test_cold_load.py']},history='B08 common13 failed Adam remains rejected; fit_covariance prototype is prior numerical source. No novelty claim for generic covariance/backtracking. Full19 differs by restoring canonical6+actual baseline and preserving coefficients. Structural arms only frozen/block/cross.',limitations=['Two accepted updates are an engineering smoke, not full research training or a gain claim.','Legal calibration constant copied from fit-only parent trace; not recalculated.','Serialization is self-contained within full19 folder and cache; model.pt alone depends on hash-bound copied assets.','Historical development partitions are reused, not independent confirmation.'])
(O/'FULL19_ENGINEERING_REPORT.json').write_text(json.dumps(summary,indent=2)+'\n','utf-8');print(json.dumps({'status':summary['status'],'tests':report,'smokes':[{k:r[k] for k in ['arm','selected_epochs','seconds','local_smoke_delta_only']} for r in smoke]}))
