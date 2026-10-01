"""One immutable job: internal selection -> fixed-step refit -> outer scoring."""
from pathlib import Path
import argparse,hashlib,json,os,socket,time,traceback
import numpy as np
from context_model import Model,fit,wmape,assert_disjoint

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path=Path(path);tmp=path.with_suffix('.partial')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(tmp,path)
def offline(*args,**kwargs):raise RuntimeError('Network forbidden in this worker')
def metric(y,p):
    w=np.abs(y-p).sum(0)/np.abs(y).sum(0)
    return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'score':float(100-50*w.sum())}
def nearest(x,y,q,k,exclude=None):
    c=x.mean(0);s=np.maximum(x.std(0),1e-6)
    a=np.clip((x-c)/s,-6,6);b=np.clip((q-c)/s,-6,6)
    dist=((b[:,None,:]-a[None,:,:])**2).mean(-1)
    if exclude is not None:dist[np.arange(len(q)),exclude]=np.inf
    ix=np.argsort(dist,axis=1)[:,:k]
    # Weighted median is the absolute-error decision for a discrete label bank.
    vals=y[ix];order=np.argsort(vals,axis=1);vals=np.take_along_axis(vals,order,1)
    w=np.exp(-np.take_along_axis(dist[np.arange(len(q))[:,None],ix],order,1));cum=w.cumsum(1)
    ind=(cum>=cum[:,-1:]/2).argmax(1)
    return vals[np.arange(len(q)),ind]

def run(jobpath):
    job=json.loads(Path(jobpath).read_text('utf-8'));root=Path(job['root']);source=Path(__file__).parent
    out=root/'results'/job['id'];out.mkdir(parents=True,exist_ok=True)
    if (out/'RESULT.json').exists():raise FileExistsError('Job already completed')
    lock=out/'RUN.lock';fd=os.open(lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd)
    start=time.monotonic()
    try:
        for name,h in job['source_hashes'].items():
            if sha(source/name)!=h:raise ValueError('Frozen source changed: '+name)
        if sha(root/'data/dataset.npz')!=job['dataset_hash']:raise ValueError('Dataset changed')
        reference=root/'data/parents'/job['fold']
        if sha(reference/'predictions.npz')!=job['parent_hash'] or sha(reference/'metadata.json')!=job['metadata_hash']:raise ValueError('Local parent changed')
        meta=json.loads((reference/'metadata.json').read_text('utf-8'))
        if meta['parent_recipe_hash']!=job['parent_recipe_hash']:raise ValueError('Wrong parent recipe')
        with np.load(root/'data/dataset.npz',allow_pickle=False) as z:x,y,ids=z['X'].astype(float),z['y'].astype(float),z['ids'].copy()
        with np.load(reference/'predictions.npz',allow_pickle=False) as z:
            a,b,tr,va=[z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx')]
            pv=z['valid_pred'].copy()
        if not np.array_equal(tr,meta['contract']['train_idx']) or not np.array_equal(va,meta['contract']['valid_idx']):raise ValueError('Parent row lineage')
        assert_disjoint(a,b);assert_disjoint(tr,va)
        if sorted(np.r_[a,b].tolist())!=sorted(tr.tolist()):raise ValueError('Selection nesting')
        cfg=job['config'];seed=job['seed'];socket.socket.connect=offline;socket.create_connection=offline;socket.getaddrinfo=offline
        def guard():
            if time.monotonic()-start>job['max_seconds'] or (root/'STOP').exists():raise TimeoutError('Bounded research budget exhausted')
        if cfg['family']=='knn':
            options=[]
            for k in [8,32,96]:
                sp=nearest(x[a],y[a,1],x[b],k);options.append((wmape(y[b,1],sp),k))
            _,k=min(options);timepred=nearest(x[tr],y[tr,1],x[va],k)
            trainpred=nearest(x[tr],y[tr,1],x[tr],k,np.arange(len(tr)))
            selected={'neighbors':k};curves={'selection':options};diagnostics={}
        else:
            sm,selection=fit(cfg,x[a],y[a,1],ids[a],seed,selection=(x[b],y[b,1],ids[b]),callback=guard)
            selected={'steps':selection['steps']}
            model,refit=fit(cfg,x[tr],y[tr,1],ids[tr],seed,fixed_steps=selected['steps'],callback=guard)
            timepred=model.predict(x[va],ids[va]);trainpred=model.predict(x[tr],ids[tr],True)
            checkpoint=out/'model.pt';model.save(checkpoint);restored=Model.load(checkpoint)
            if not np.array_equal(timepred,restored.predict(x[va],ids[va])):raise ValueError('Parameter replay differs')
            curves={'selection':selection['curves'],'refit':refit['curves']}
            shuffled_labels=model.bank_y.numpy()[np.random.default_rng(seed+8).permutation(len(tr))]
            altered=model.predict(x[va],ids[va],reference_label_override=shuffled_labels)
            diagnostics={'reference_label_shuffle_time_wmape':wmape(y[va,1],altered),
                'shuffle_prediction_mean_absolute_change':float(abs(altered-timepred).mean()),'saved_parameter_replay_exact':True}
        pred=pv.copy();pred[:,1]=timepred
        score,parent=metric(y[va],pred),metric(y[va],pv)
        if not np.isfinite(pred).all() or (pred<=0).any():raise ValueError('Invalid predictions')
        result={'job_id':job['id'],'round':job['round'],'family':cfg['family'],'fold':job['fold'],'config':cfg,'seed':seed,
            'status':'completed','local_only':True,'historically_reused_development_folds':True,'pristine_holdout':False,
            'source_hashes':job['source_hashes'],'dataset_hash':job['dataset_hash'],'parent_recipe_hash':job['parent_recipe_hash'],
            'parent_hash':job['parent_hash'],'selection_rows':len(b),'fit_rows':len(tr),'outer_rows':len(va),
            'selected_settings':selected,'metrics':score,'matched_local_T2':parent,'score_delta':score['score']-parent['score'],
            'training_leave_self_out_wmape_time':wmape(y[tr,1],trainpred),'diagnostics':diagnostics,
            'external_weights_used':False,'test_files_used':False,'official_feedback_used':False,'query_targets_used_for_selection':False,
            'reference_bank_fit_rows_only':True,'elapsed_seconds':time.monotonic()-start}
        np.savez_compressed(out/'predictions.npz',valid_idx=va,prediction=pred,parent=pv)
        write(out/'CURVES.json',curves);write(out/'RESULT.json',result)
        print(json.dumps({'job':job['id'],'steps':selected,'delta':result['score_delta'],'seconds':result['elapsed_seconds']},ensure_ascii=False),flush=True)
    except Exception:
        write(out/'FAILED.json',{'job':job['id'],'traceback':traceback.format_exc(),'seconds':time.monotonic()-start});raise
    finally:lock.unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',type=Path,required=True);run(p.parse_args().job)
