"""Search worker sees inner search slices only; final worker starts after freeze."""
from pathlib import Path
import argparse,json,time,traceback,os
import numpy as np
from common import read,write,sha,block_network
from architecture import fit,Model,wmape,disjoint,critic

def run(jobpath):
    j=read(jobpath);root=Path(j['root']);out=root/'results'/j['id'];out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists() or (out/'FAILED.json').exists():raise RuntimeError('Do not rerun completed/failed immutable job')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);start=time.monotonic()
    try:
        for n,h in j['sources'].items():
            if sha(Path(__file__).parent/n)!=h:raise ValueError('Source snapshot changed')
        if sha(j['data'])!=j['data_sha256']:raise ValueError('Input partition changed')
        block_network();critic(j['graph'])
        def guard():
            if time.monotonic()-start>1200 or (root/'STOP').exists():raise TimeoutError('Finite resource budget ended')
        with np.load(j['data'],allow_pickle=False) as z:
            if j['mode']=='search':
                if set(z.files)!={'fit_x','fit_y','fit_ids','query_x','query_y','query_ids'}:raise ValueError('Search worker has forbidden fields')
                x,y,ids,q,qy,qids=[z[k].copy() for k in ('fit_x','fit_y','fit_ids','query_x','query_y','query_ids')]
                disjoint(ids,qids)
                model,trace=fit(j['graph'],x,y,ids,j['seed'],(q,qy,qids),guard=guard)
                prediction=model.predict(q,qids);train=model.predict(x,ids,True)
                result={'id':j['id'],'node_id':j['node_id'],'mode':'search','status':'completed','round':j['round'],
                  'graph':j['graph'],'parent':j['parent'],'edits':j['edits'],'search_wmape':wmape(qy,prediction),
                  'fit_wmape':wmape(y,train),'gap':wmape(qy,prediction)-wmape(y,train),
                  'selected_steps':trace['steps'],'parameters':trace['parameters'],
                  'fit_rows':len(x),'query_rows':len(q),'only_nested_search_data':True,'audit_and_outer_data_loaded':False}
                np.savez_compressed(out/'prediction.npz',prediction=prediction)
            else:
                # Final input is created only after autonomous graph selections freeze.
                x,y,ids=z['X'].copy(),z['y'].copy(),z['ids'].copy()
                a,b,tr,va=[z[k].copy() for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
                disjoint(a,b);disjoint(tr,va)
                if sorted(np.r_[a,b].tolist())!=sorted(tr.tolist()):raise ValueError('Nested final selection')
                sm,selection=fit(j['graph'],x[a],y[a,1],ids[a],j['seed'],(x[b],y[b,1],ids[b]),guard=guard)
                model,refit=fit(j['graph'],x[tr],y[tr,1],ids[tr],j['seed'],fixed_steps=selection['steps'],guard=guard)
                prediction=model.predict(x[va],ids[va]);parent=z['parent'].copy();output=parent.copy();output[:,1]=prediction
                errors=np.abs(output-y[va]).sum(0)/np.abs(y[va]).sum(0)
                old=np.abs(parent-y[va]).sum(0)/np.abs(y[va]).sum(0)
                result={'id':j['id'],'mode':'final','status':'completed','graph':j['graph'],'fold':j['fold'],'role':j['role'],
                  'selected_steps':selection['steps'],'wmape_time':float(errors[1]),'parent_wmape_time':float(old[1]),
                  'score_delta_vs_matched_local_T2':float(50*(old[1]-errors[1])),
                  'local_score':float(100-50*errors.sum()),'local_T2_score':float(100-50*old.sum()),
                  'no_official_scores_used':True,'reused_development_folds':True,'pristine_holdout':False,
                  'recipe_hash':j['parent_recipe_hash'],'outer_used_only_after_freeze':True}
                trace={'internal_selection':selection,'refit':refit};np.savez_compressed(out/'prediction.npz',prediction=output,parent=parent,valid_idx=va)
                q=x[va];qids=ids[va]
            model.save(out/'model.pkl');restored=Model.load(out/'model.pkl')
            replay=restored.predict(q,qids)
            if not np.array_equal(prediction,replay):raise ValueError('Model replay changed prediction')
            if not np.isfinite(prediction).all() or (prediction<=0).any():raise ValueError('Prediction values')
            result.update(elapsed_seconds=time.monotonic()-start,exact_model_replay=True,seed=j['seed'],sources=j['sources'],
              data_sha256=j['data_sha256'],external_weights=False,query_labels_used_as_inputs=False)
            write(out/'CURVES.json',trace);write(out/'RESULT.json',result)
            print(json.dumps({'job':j['id'],'mode':j['mode'],'seconds':result['elapsed_seconds'],
              'value':result.get('search_wmape',result.get('score_delta_vs_matched_local_T2'))}),flush=True)
    except Exception:
        write(out/'FAILED.json',{'id':j['id'],'traceback':traceback.format_exc()});raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
