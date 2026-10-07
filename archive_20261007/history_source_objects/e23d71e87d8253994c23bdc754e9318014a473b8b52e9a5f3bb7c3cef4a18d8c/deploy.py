from __future__ import annotations
import argparse,json,platform,importlib.metadata,time,hashlib
from pathlib import Path
import numpy as np,pandas as pd,joblib
from core import Anchor,SEEDS,read_train,read_test,UC
from additive import AdditiveCandidate
from matern_basis import Matern32JointBasis,combine_v13

IRON35=dict(name='v10_i35',target=0,c=.35,gamma=1.,alpha=.3,pair_weight=0.,weight=.5)
IRON50=dict(name='v10_i50',target=0,c=.50,gamma=1.,alpha=.3,pair_weight=0.,weight=.5)
TIME=dict(name='v10_t',target=1,c=0.,gamma=1.,alpha=.03,pair_weight=.25,weight=.75)
M32=dict(gamma=.35,centers=13,alpha=.3,c=.35,weight=.5)
PACKAGES=['numpy','pandas','scipy','scikit-learn','catboost','joblib']

def sha256(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def environment():return {'python':platform.python_version(),'packages':{p:importlib.metadata.version(p) for p in PACKAGES}}

def combine_v10(base,time_raw,z35,z50):
    base=np.asarray(base,float);time_raw=np.asarray(time_raw,float);z35=np.asarray(z35,float);z50=np.asarray(z50,float)
    tp=.25*base[:,1]+.75*time_raw
    r35=np.exp(z35+.35*np.log(tp));r50=np.exp(z50+.50*np.log(tp));geo=np.sqrt(r35*r50)
    iron=.5*base[:,0]+.5*geo
    out=np.c_[iron,tp]
    if out.shape!=base.shape or not np.isfinite(out).all() or (out<=0).any():raise ValueError('invalid V10 prediction')
    return out

def fit_bundle(D):
    anchor=Anchor(seeds=SEEDS,historical=False).fit(D)
    i35=AdditiveCandidate(IRON35,anchor).fit(D);i50=AdditiveCandidate(IRON50,anchor).fit(D);tm=AdditiveCandidate(TIME,anchor).fit(D)
    yjoint=np.c_[np.log(D.tap_iron.to_numpy(float)),np.log(D.tap_time_len.to_numpy(float))]
    m32=Matern32JointBasis(M32['gamma'],M32['centers'],M32['alpha']).fit(D[UC].to_numpy(float),yjoint)
    return {'version':'V13_matern32_joint','anchor':anchor,'i35':i35,'i50':i50,'time':tm,'m32':m32,
            'config':{'iron35':IRON35,'iron50':IRON50,'time':TIME,'m32':M32},'environment':environment()}

def predict_bundle(bundle,D):
    base=bundle['anchor'].predict_all(D)['V7A']
    traw=bundle['time'].raw(D,{'V7A':base})
    z35=bundle['i35'].main.predict(D[bundle['i35'].cols].to_numpy(float));z50=bundle['i50'].main.predict(D[bundle['i50'].cols].to_numpy(float))
    v10=combine_v10(base,traw,z35,z50)
    q=bundle['m32'].predict(D[UC].to_numpy(float))
    return combine_v13(v10,q,c=M32['c'],weight=M32['weight'])

def write_result(D,p,path):
    if len(D)!=len(p) or not D.sample_id.is_unique or not np.isfinite(p).all() or (p<0).any():raise ValueError('bad output')
    pd.DataFrame({'sample_id':D.sample_id.astype(str),'pred_tap_iron':p[:,0],'pred_tap_time_len':p[:,1]}).to_csv(path,index=False,float_format='%.10f')

def load_bundle(md):
    manifest=json.loads((md/'manifest.json').read_text());p=md/'pipeline.joblib'
    if sha256(p)!=manifest['pipeline_sha256']:raise ValueError('model checksum mismatch')
    if environment()['packages']!=manifest['environment']['packages']:raise RuntimeError('dependency mismatch')
    return joblib.load(p)

def main():
    ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='cmd',required=True)
    tr=sub.add_parser('train');tr.add_argument('--data-dir',type=Path,required=True);tr.add_argument('--model-dir',type=Path,required=True)
    pr=sub.add_parser('predict');pr.add_argument('--data-dir',type=Path,required=True);pr.add_argument('--model-dir',type=Path,required=True);pr.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();t=time.monotonic()
    if a.cmd=='train':
        D=read_train(a.data_dir);a.model_dir.mkdir(parents=True,exist_ok=True);p=a.model_dir/'pipeline.joblib'
        if p.exists():raise FileExistsError(p)
        b=fit_bundle(D);joblib.dump(b,p,compress=3)
        m={'version':b['version'],'status':'candidate_unscored','pipeline_sha256':sha256(p),'bytes':p.stat().st_size,'environment':environment(),'config':b['config'],'seeds':SEEDS,'train_rows':len(D)}
        (a.model_dir/'manifest.json').write_text(json.dumps(m,indent=2));print(json.dumps({'status':'trained','seconds':time.monotonic()-t,**m}))
    else:
        D=read_test(a.data_dir);b=load_bundle(a.model_dir);p=predict_bundle(b,D);write_result(D,p,a.output);print(json.dumps({'status':'predicted','rows':len(D),'seconds':time.monotonic()-t,'result_sha256':sha256(a.output)}))
if __name__=='__main__':main()
