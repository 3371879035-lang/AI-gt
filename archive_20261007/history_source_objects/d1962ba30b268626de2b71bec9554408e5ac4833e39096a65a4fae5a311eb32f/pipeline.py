"""Reproducible CPU training/inference and strict preliminary ZIP generation.

Examples (run from solution directory):
  python pipeline.py train --data ../input --out output
  python pipeline.py predict --data ../input --model-dir output/models --out reproduced
"""
from __future__ import annotations
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','4')
import argparse,csv,hashlib,json,time,zipfile
from pathlib import Path
import numpy as np
from catboost import CatBoostRegressor
from core import read_rows,write_submission,OUTPUT_COLS
from features import build_features
from models import fit_model,predict_model

def check_output(path: Path, expected_ids: list[str]) -> dict:
    with path.open(encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f)
        if reader.fieldnames!=OUTPUT_COLS: raise ValueError('Incorrect CSV columns')
        rows=list(reader)
    actual=[r['sample_id'] for r in rows]
    if actual!=expected_ids or len(set(actual))!=len(actual): raise ValueError('IDs/order/coverage mismatch')
    a=np.array([[float(r[c]) for c in OUTPUT_COLS[1:]] for r in rows])
    if not np.isfinite(a).all() or (a<=0).any(): raise ValueError('Invalid predictions')
    return {'row_count':len(rows),'columns':OUTPUT_COLS,'unique_ids':len(set(actual)),
            'all_finite':True,'all_positive':True,'exact_test_id_order':True,
            'min_predictions':a.min(0).tolist(),'max_predictions':a.max(0).tolist(),
            'mean_predictions':a.mean(0).tolist(),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}

def save_bundle(bundle,directory,name):
    directory.mkdir(exist_ok=True,parents=True)
    info={k:v for k,v in bundle.items() if k!='models'};info['cols']=bundle['cols'].tolist()
    if bundle['kind']!='cat': raise ValueError('This frozen final pipeline expects native CatBoost models')
    info['files']=[]
    for j,m in enumerate(bundle['models']):
        fn=f'{name}_{j}.cbm';m.save_model(str(directory/fn));info['files'].append(fn)
    return info

def load_bundle(info,directory):
    bundle=dict(info); bundle['cols']=np.asarray(info['cols'],int);bundle['models']=[]
    for fn in info['files']:
        m=CatBoostRegressor();m.load_model(str(directory/fn));bundle['models'].append(m)
    return bundle

def execute(mode,data,out,model_dir=None,selection=None,team_name='teamname'):
    tick=time.time();out=Path(out);out.mkdir(exist_ok=True,parents=True)
    if any(c in team_name for c in ['/', '\\', '\n', '\r']): raise ValueError('Team name cannot contain path separators')
    X,y,t,end,meta=build_features(data);n=len(y);ids=meta['ids'][n:];names=meta['feature_names']
    if mode=='train':
        choice=json.loads(Path(selection).read_text(encoding='utf-8')); model_dir=out/'models'
        # No training outcome finishing after the first target begins is available.
        eligible=end<=t[n:].min()
        bundles={};manifest={'selection':choice,'features':names,'train_count':int(eligible.sum()),'bundles':{}}
        importance=[]
        for name,config in choice['model_configs'].items():
            b=fit_model(X[:n][eligible],y[eligible],t[:n][eligible],names,config,seed=choice['seed']);bundles[name]=b
            manifest['bundles'][name]=save_bundle(b,model_dir,name)
            for j,m in enumerate(b['models']):
                target='rate_ton_per_min' if config.get('target_mode')=='rate' and j==0 else ('tap_time_len' if j==1 else 'tap_iron')
                for col,v in zip(b['cols'],m.get_feature_importance()):
                    importance.append({'model':name,'target':target,'feature':names[col],'importance':float(v)})
        (model_dir/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
        with (out/'feature_importance.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(importance[0]));w.writeheader();w.writerows(sorted(importance,key=lambda r:(r['target'],-r['importance'])))
    else:
        model_dir=Path(model_dir);manifest=json.loads((model_dir/'manifest.json').read_text(encoding='utf-8'))
        choice=manifest['selection']
        if manifest['features']!=names: raise ValueError('Feature definitions/order changed')
        bundles={name:load_bundle(info,model_dir) for name,info in manifest['bundles'].items()}
    p=np.zeros((len(ids),2))
    for name,weight in choice['weights'].items():
        if name=='naive':
            cols=[names.index('hist_same_28d_iron_median'),names.index('hist_same_28d_time_median')]
            pp=X[n:,cols]
            if np.isnan(pp).any(): raise ValueError('Missing history for naive branch')
        else: pp=predict_model(bundles[name],X[n:])
        p += weight*pp
    result=out/'result.csv';write_submission(result,ids,p)
    # Validate against the ORIGINAL test file, independently of feature metadata.
    expected=[r['sample_id'] for r in read_rows(Path(data)/'test/test_a_samples.csv')]
    check=check_output(result,expected)
    zpath=out/f'{team_name}_bf_tap_predict_prelim.zip'
    with zipfile.ZipFile(zpath,'w',compression=zipfile.ZIP_DEFLATED) as z:z.write(result,arcname='result.csv')
    with zipfile.ZipFile(zpath) as z:
        if z.namelist()!=['result.csv']: raise ValueError('ZIP must contain ONLY result.csv at root')
        if z.read('result.csv')!=result.read_bytes(): raise ValueError('ZIP content mismatch')
    check.update({'zip_entries':['result.csv'],'feature_count':len(names),
                  'selected_feature_count':{k:len(b['cols']) for k,b in bundles.items()},
                  'trained_samples':manifest['train_count'],'mode':mode,'elapsed_seconds':time.time()-tick,
                  'zip_sha256':hashlib.sha256(zpath.read_bytes()).hexdigest()})
    (out/'submission_checks.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
    print(json.dumps(check,indent=2)); return check

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['train','predict'])
    p.add_argument('--data',required=True,help='Directory containing train/ and test/')
    p.add_argument('--out',default='output');p.add_argument('--model-dir',default='output/models')
    p.add_argument('--selection',default=str(Path(__file__).with_name('selection.json')))
    p.add_argument('--team-name',default='teamname');a=p.parse_args()
    execute(a.mode,a.data,a.out,a.model_dir,a.selection,a.team_name)
