import pathlib,json,sys,numpy as np
O=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(O));import world_decoder as w
with np.load(O/'data/dataset.npz') as z:X=z['X'];names=z['names'].tolist()
checks=[]
for fold in ['dev0','dev1']:
 m=w.World.load(O/f'artifacts/bounded_{fold}_frozen_world/model.pt');a=json.loads((O/f'data/warm_experts/{fold}/manifest.json').read_text())['refit'];x=X[a['query_idx']];pred=m.predict(x);worldpred=np.mean([v.predict(x)[:,1] for v in m.worlds],axis=0);err=float(abs(pred[:,1]-worldpred).max());assert err<1e-10
 assert np.array_equal(pred,m.predict(x,np.zeros_like(pred)))
 altered=x[:4].copy();altered[:,names.index('coal_rate')]+=.1;assert not np.array_equal(pred[:4],m.predict(altered))
 checks.append(dict(fold=fold,zero_shift_exact_actual_teacherworld_mean_max_abs=err,parent_argument_independent=True,arbitrary_X_changes_prediction=True,original_coefficient_sum=float(m.coefficients.sum()),teacher_world_count=len(m.worlds)))
p=O/'TEACHER_WORLD_ENGINEERING_REPORT.json';r=json.loads(p.read_text());r['actual_function_control_tests']=checks;r['source_hashes']['test_function.py']=w.sha(pathlib.Path(__file__));p.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n','utf-8');print(checks)
