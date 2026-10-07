"""Frozen V20Y iron predictor. No test labels or reference predictions in fit/predict.

Historical functions in core/additive/v16_pipeline/v17_pipeline are preserved.
This module only packages the already-scored V18E -> V19A Iron extrapolation.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import csv
import hashlib
import io
import json
from pathlib import Path
import time
import warnings
import zipfile
import joblib
import numpy as np
from catboost import CatBoostRegressor
from core import ALL_FEATURES, UC, read_train, read_test
from v16_pipeline import IMQJointBasis
from v17_pipeline import fit_v17, predict_v17

COLS=['sample_id','pred_tap_iron','pred_tap_time_len']
TARGETS=['tap_iron','tap_time_len']
VERSION='V20Y_Iron2p5_V18E_Time'
CONFIG={'version':VERSION,'iron_extrapolation':2.5,'new_cat_weight_in_v19a':0.15,
        'latent_c':0.35,'v18e_direction':1.5,'bag_seed':891,'bags':32,'bag_fraction':0.8,
        'bag_quantiles':[0.06,0.94],'new_cat_seeds':[42,137,271],
        'new_cat':{'iterations':700,'depth':3,'learning_rate':0.035,'l2_leaf_reg':10,
                   'loss_function':'MAE'},'parent_text_decimals':10}

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def write_json(path,obj):
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')

def engineered(d):
    x=d[ALL_FEATURES].copy();eps=1e-6
    x['press_balance']=x.upper_press_diff-x.lower_press_diff
    x['lower_press_share']=x.lower_press_diff/(x.total_press_diff.abs()+eps)
    x['upper_press_share']=x.upper_press_diff/(x.total_press_diff.abs()+eps)
    x['fuel_quality_ratio']=x.fuel_rate/(x.all_quality.abs()+eps)
    x['coke_quality_ratio']=x.coke_rate/(x.all_quality.abs()+eps)
    x['coal_coke_ratio']=x.coal_rate/(x.coke_rate.abs()+eps)
    x['fuel_coke_ratio']=x.fuel_rate/(x.coke_rate.abs()+eps)
    x['air_oxy_ratio']=x.air_volume/(x.oxygen.abs()+eps)
    x['thermal_gap']=x.hot_air_temp-x.furnace_throat_temp
    return x

def validate_prediction(ids,p):
    ids=list(map(str,ids));p=np.asarray(p,float)
    if not ids or any(not x.strip() for x in ids) or len(set(ids))!=len(ids):
        raise ValueError('empty or duplicate sample IDs')
    if p.shape!=(len(ids),2) or not np.isfinite(p).all() or (p<=0).any():
        raise ValueError('invalid prediction shape/nonfinite/nonpositive value')
    return True

def combine(e,a):
    e=np.asarray(e,float);a=np.asarray(a,float)
    if e.shape!=a.shape or e.ndim!=2 or e.shape[1]!=2:raise ValueError('parent shapes')
    out=e.copy();out[:,0]=e[:,0]+2.5*(a[:,0]-e[:,0])
    validate_prediction(map(str,range(len(out))),out)
    return out

class V20Y:
    """Fits only the scored ancestry. V19A's unused Time experiments are omitted."""
    def fit(self,d):
        self.config=dict(CONFIG)
        self.v17=fit_v17(d)
        y=np.log(d[TARGETS].to_numpy(float))
        self.old_cat=CatBoostRegressor(iterations=350,depth=4,learning_rate=.035,
            l2_leaf_reg=10,loss_function='MAE',random_seed=42,thread_count=1,
            verbose=False,allow_writing_files=False).fit(engineered(d),y[:,0]-.35*y[:,1])
        rng=np.random.default_rng(891);self.bags=[]
        for _ in range(32):
            ix=rng.choice(len(d),round(.8*len(d)),replace=True)
            self.bags.append(IMQJointBasis(qlo=.06,qhi=.94).fit(d.iloc[ix],y[ix]))
        latent=np.exp(y[:,0]-.35*y[:,1]);self.new_cats=[]
        for seed in [42,137,271]:
            m=CatBoostRegressor(**CONFIG['new_cat'],random_seed=seed,thread_count=1,
                verbose=False,allow_writing_files=False).fit(d[UC],latent)
            self.new_cats.append(m)
        return self
    def parents(self,d):
        if self.config!=CONFIG:raise ValueError('model config mismatch')
        d=d.drop(columns=TARGETS,errors='ignore')
        parts=predict_v17(self.v17,d,True);v17=parts['V17'];v16=parts['V16']
        q=np.mean([m.predict(d) for m in self.bags],axis=0)
        nl=np.exp(q[:,0]-.35*q[:,1]+.35*np.log(v17[:,1]))
        old_latent=2*v17[:,0]-v16[:,0]
        old_cat=np.exp(self.old_cat.predict(engineered(d))+.35*np.log(v17[:,1]))
        e=v17.copy();e[:,0]+=1.5*(.5*(nl-old_latent)+.1*(old_cat-v17[:,0]))
        new_latent=np.mean([m.predict(d[UC]) for m in self.new_cats],axis=0)
        a=e.copy();a[:,0]=e[:,0]+.15*(new_latent*e[:,1]**.35-old_cat)
        return e,a
    def predict(self,d):
        e,a=self.parents(d)
        # Original submission used parent CSV values printed to 10 decimal places.
        # Do not read or look up reference predictions at inference time.
        e=np.array([[float(f'{v:.10f}') for v in row] for row in e])
        a=np.array([[float(f'{v:.10f}') for v in row] for row in a])
        return combine(e,a)

def read_rows(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f)
        if r.fieldnames!=COLS:raise ValueError('CSV columns differ')
        rows=list(r)
    validate_prediction([r['sample_id'] for r in rows],[[float(r[k]) for k in COLS[1:]] for r in rows])
    return rows

def compare(reference,generated,atol=1e-8):
    def parsed(rows):
        ids=[r['sample_id'] for r in rows];p=np.array([[float(r[k]) for k in COLS[1:]] for r in rows])
        validate_prediction(ids,p);return ids,p
    ri,rp=parsed(reference);gi,gp=parsed(generated)
    if set(ri)!=set(gi):raise ValueError('reference/generated ID sets differ')
    lookup={s:j for j,s in enumerate(gi)};gp=gp[[lookup[s] for s in ri]]
    delta=np.abs(rp-gp)
    result={'rows':len(ri),'order_equal':ri==gi,'max_abs_difference':float(delta.max()),
            'mean_abs_difference':float(delta.mean()),'target_max_abs_difference':delta.max(axis=0).tolist(),
            'absolute_tolerance':atol,'passed':bool(np.all(delta<=atol))}
    if not result['passed']:raise ValueError(json.dumps(result))
    return result

def export(ids,p,out):
    out=Path(out)
    if out.exists():raise FileExistsError(f'Refusing to overwrite: {out}')
    validate_prediction(ids,p)
    f=io.StringIO(newline='');w=csv.writer(f,lineterminator='\n');w.writerow(COLS)
    for s,v in zip(ids,p):w.writerow([s,f'{v[0]:.10f}',f'{v[1]:.10f}'])
    out.mkdir(parents=True);payload=f.getvalue().encode('utf-8')
    (out/'result.csv').write_bytes(payload)
    info=zipfile.ZipInfo('result.csv',(2026,9,26,10,34,42))
    info.compress_type=zipfile.ZIP_DEFLATED;info.external_attr=2175008768
    with zipfile.ZipFile(out/'submission.zip','w') as z:z.writestr(info,payload,compresslevel=6)
    with zipfile.ZipFile(out/'submission.zip') as z:
        assert z.testzip() is None and z.namelist()==['result.csv']
    return {'rows':len(ids),'csv_sha256':digest(out/'result.csv'),'zip_sha256':digest(out/'submission.zip')}

def train(data_dir,model_dir):
    model_dir=Path(model_dir)
    if model_dir.exists():raise FileExistsError(f'Refusing to overwrite: {model_dir}')
    d=read_train(data_dir);start=time.time()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter('always');model=V20Y().fit(d)
    model_dir.mkdir(parents=True);joblib.dump(model,model_dir/'pipeline.joblib',compress=3)
    report={'version':VERSION,'rows':len(d),'seconds':time.time()-start,'config':CONFIG,
      'input_hashes':{n:digest(Path(data_dir)/n) for n in ['train_samples.csv','train_features.csv']},
      'model_sha256':digest(model_dir/'pipeline.joblib'),'warnings':[str(w.message) for w in captured],
      'test_data_read_for_training':False,'reference_predictions_read_for_training':False}
    write_json(model_dir/'TRAIN.json',report);return report

def predict(data_dir,model_dir,out):
    q=read_test(data_dir);model_path=Path(model_dir)/'pipeline.joblib'
    meta=json.loads((Path(model_dir)/'TRAIN.json').read_text())
    if digest(model_path)!=meta['model_sha256']:raise ValueError('Model file hash mismatch')
    # Only load this project's verified/trusted model, never untrusted joblib files.
    model=joblib.load(model_path);p=model.predict(q)
    return export(q.sample_id.astype(str).tolist(),p,out)
