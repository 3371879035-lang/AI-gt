import pathlib,json,hashlib,sys,numpy as np,torch
O=pathlib.Path(__file__).resolve().parent;H=pathlib.Path(r'D:\AI+钢铁2\research\20261001_until20');sys.path.insert(0,str(O));from semantic_branch_interface import SemanticBranchLogShift,paired_control_definition
p=O/'HONEST_INFORMATION_DIAGNOSTIC.json';r=json.loads(p.read_text());history=[]
for prefix in ['S2_C078','S2_C079','S2_C080','S2_C084','S2_C085','S2_C086']:
 for f in sorted((H/'results').glob(prefix+'*.json')):
  a=json.loads(f.read_text());history.append(dict(path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest(),experiment=a['experiment_id'],family=a['family'],split=a['split'],status=a['status'],selected_epochs=a['selected_epochs'],official_scores_used_for_fitting=a['official_scores_used_for_fitting'],outer_labels_used_for_selection=a['outer_labels_used_for_selection'],feature_bundle_sha256=a.get('feature_bundle_sha256')))
r['actual19_conditional_and_capacity_results']=history;r['same_model_paired_causal_interface']=paired_control_definition();r['source_hashes'].append(dict(path=str(O/'semantic_branch_interface.py'),sha256=hashlib.sha256((O/'semantic_branch_interface.py').read_bytes()).hexdigest()))
with np.load(O/'dev0_selection_fit_components.npz') as z:
 logs=torch.tensor(z['oof_log_members'],dtype=torch.float64);fixed=torch.tensor(z['oof_fixed'],dtype=torch.float64);c=z['coefficients'];m=SemanticBranchLogShift(2,c);design=torch.zeros((len(logs),2),dtype=torch.float64);pred=m(design,logs,fixed);expected=np.exp(z['oof_log_members'])@c+z['oof_fixed'];err=float(abs(pred.detach().numpy()-expected).max());assert err<1e-10
r['interface_engineering_test']=dict(zero_log_shift_preserves_true_full19_OOF_function=True,max_abs=err,no_training=True);p.write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n','utf-8');print(json.dumps({'historical_completed_records':len(history),'statuses':sorted(set(a['status'] for a in history)),'zero_init_error':err}))
