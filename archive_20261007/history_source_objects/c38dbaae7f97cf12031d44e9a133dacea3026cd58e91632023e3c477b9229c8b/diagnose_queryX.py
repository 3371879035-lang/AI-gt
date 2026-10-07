import pathlib,json,sys,numpy as np
O=pathlib.Path(__file__).resolve().parent;sys.path.insert(0,str(O));import world_decoder as w
with np.load(O/'data/dataset.npz') as d:X=d['X'];names=d['names'].tolist()
results=[]
for fold in ['dev0','dev1']:
 a=json.loads((O/f'data/warm_experts/{fold}/manifest.json').read_text())['selection'];config=dict(fit_idx=a['fit_idx'],query_idx=a['query_idx']);b,ck,src,c=w.load_stage(config,X[a['fit_idx']],X[a['query_idx']],names);b['_current_fit']=a['fit_idx'];b['_current_query']=a['query_idx']
 with np.load(O/f'{fold}_selection_fit_components.npz') as z:logs=z['oof_log_members']
 design=np.c_[X[a['fit_idx']],logs];m=w.World(dict(arm='frozen_world'),names,b,ck,src,c,design.mean(0),np.maximum(design.std(0),1e-5));pred=m.predict(X[a['query_idx']]);full=m.reference.predict(X[a['query_idx']]);err=pred-full;results.append(dict(fold=fold,query_rows=len(pred),no_query_labels=True,mean_abs_function_delta=abs(err).mean(0).tolist(),signed_delta_mean=err.mean(0).tolist(),max_abs_function_delta=abs(err).max(0).tolist(),relative_Time_delta_std=float((err[:,1]/full[:,1]).std()),teacher_train_rows=[len(x.binding['teacher_fit_idx']) for x in m.worlds]))
(O/'QUERY_X_FUNCTION_DIAGNOSTIC.json').write_text(json.dumps(results,indent=2)+'\n','utf-8');print(json.dumps(results))
