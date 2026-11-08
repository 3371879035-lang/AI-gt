"""Reproducible training, prediction and validation for the reconstruction candidate."""
from env18 import *
from model18 import Round18Regressor
from joblib import Parallel,delayed
import argparse,warnings,zipfile

def save_csv(p,output):
    f=pd.DataFrame({'sample_id':TEST.sample_id.to_numpy(),'pred_tap_iron':p[:,0],'pred_tap_time_len':p[:,1]})
    assert f.sample_id.is_unique and len(f)==548 and np.isfinite(p).all() and (p>0).all()
    f.to_csv(output,index=False,float_format='%.10f')

def validate_fold(n,s,k,rebuild=False):
    out=ROOT18/f'validation/{n}_{s}_{k}.npz'
    if out.exists() and not rebuild:return
    tr,va=fold_indices(n,s,len(Y))[k];start=time.time();cold=False
    with threadpool_limits(1),warnings.catch_warnings(record=True) as w:
        if cachefile(n,s,k).exists() and not rebuild:
            c=load_cache(n,s,k);b=c['model'];inner=c['inner']
        else:
            cold=True;inner=inner_oof(X.iloc[tr],Y[tr]);b=Round16Regressor().fit(X.iloc[tr],Y[tr],CTX,inner)
        m=Round18Regressor().fit(X.iloc[tr],Y[tr],CTX,inner,b)
        pb,components=m.components(X.iloc[va]);p=pb*np.exp(sum(components.values()))
        transfer=pb*np.exp(sum(v for a,v in components.items() if not a.startswith('curvature')))
        np.savez_compressed(out,train_indices=tr,validation_indices=va,actual=Y[va],baseline=pb,candidate=p,transfer=transfer,**components)
    rec=dict(folds=n,seed=s,fold=k,seconds=time.time()-start,base16_new_refits=int(cold),inner_r8_new_refits=3*int(cold),new_modules_fitted=5,base=metrics(Y[va],pb),candidate=metrics(Y[va],p),warnings=[str(a.message) for a in w])
    out.with_suffix('.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True)

def train(dest):
    dest=Path(dest);dest.mkdir(parents=True,exist_ok=True);start=time.time()
    with threadpool_limits(1),warnings.catch_warnings(record=True) as w:
        inner=inner_oof(X,Y);b=Round16Regressor().fit(X,Y,CTX,inner);m=Round18Regressor().fit(X,Y,CTX,inner,b);p=m.predict(XT)
        joblib.dump(m,dest/'model18.joblib',compress=3);save_csv(p,dest/'result.csv');save_csv(b.predict(XT),dest/'base16.csv')
        save_csv(joblib.load(dest/'model18.joblib').predict(XT),dest/'reloaded.csv')
    rec=dict(elapsed_seconds=time.time()-start,csv_sha256=file_hash(dest/'result.csv'),base16_csv_sha256=file_hash(dest/'base16.csv'),reload_identical=file_hash(dest/'result.csv')==file_hash(dest/'reloaded.csv'),warnings=[str(a.message) for a in w],inner_refits=3,base16_refits=1)
    (dest/'manifest.json').write_text(json.dumps(rec,indent=2));print(json.dumps(rec),flush=True)

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['validate','train','predict']);a.add_argument('--seeds',nargs='+',type=int,default=SEEDS);a.add_argument('--folds',nargs='+',type=int,default=[3,5]);a.add_argument('--jobs',type=int,default=3);a.add_argument('--rebuild',action='store_true');a.add_argument('--output-dir',default=str(ROOT18/'outputs'));a=a.parse_args()
    if a.action=='validate':Parallel(n_jobs=a.jobs)(delayed(validate_fold)(n,s,k,a.rebuild) for s in a.seeds for n in a.folds for k in range(n))
    elif a.action=='train':train(a.output_dir)
    else:
        d=Path(a.output_dir)
        with threadpool_limits(1):m=joblib.load(d/'model18.joblib');save_csv(m.predict(XT),d/'reloaded.csv')
        print(dict(sha256=file_hash(d/'reloaded.csv'),identical=file_hash(d/'reloaded.csv')==file_hash(d/'result.csv')))
