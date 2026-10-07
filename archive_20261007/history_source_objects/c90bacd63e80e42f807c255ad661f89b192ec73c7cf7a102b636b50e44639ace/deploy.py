"""Frozen V8 additive-dual candidate: end-to-end train and model-only inference.
Run with a trusted model archive only; joblib is a pickle-based format.
"""
from __future__ import annotations
import argparse
import importlib.metadata
import json
import platform
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from core import Anchor, SEEDS, read_train, read_test, sha256
from additive import AdditiveCandidate

IRON = dict(name='addk_t0_g1_a0.3_p0', target=0, c=.35,
            gamma=1., alpha=.3, pair_weight=0., weight=.5)
TIME = dict(name='addk_t1_g1_a0.03_p0.25', target=1, c=0.,
            gamma=1., alpha=.03, pair_weight=.25, weight=.5)
PACKAGES = ['numpy','pandas','scipy','scikit-learn','catboost','joblib']

def environment() -> dict:
    return {'python':platform.python_version(),
            'packages':{p:importlib.metadata.version(p) for p in PACKAGES}}

def validate_predictions(pred: np.ndarray, n: int) -> None:
    if pred.shape != (n,2):
        raise ValueError('prediction shape mismatch')
    if not np.isfinite(pred).all() or (pred < 0).any():
        raise ValueError('predictions must be finite and nonnegative')

def combine_targets(anchor: np.ndarray, iron: np.ndarray, time_pred: np.ndarray) -> np.ndarray:
    """Combine independently evaluated target edits; no new-Time -> Iron feedback."""
    for p in [anchor,iron,time_pred]:validate_predictions(p,len(anchor))
    if not np.array_equal(iron[:,1],anchor[:,1]):
        raise ValueError('iron branch changed Time')
    if not np.array_equal(time_pred[:,0],anchor[:,0]):
        raise ValueError('time branch changed Iron')
    return np.column_stack([iron[:,0],time_pred[:,1]])

def fit_bundle(data: pd.DataFrame) -> dict:
    anchor=Anchor(seeds=SEEDS,historical=False).fit(data)
    return {'anchor':anchor,
            'iron':AdditiveCandidate(IRON,anchor).fit(data),
            'time':AdditiveCandidate(TIME,anchor).fit(data),
            'version':'V8_additive_dual', 'config':{'iron':IRON,'time':TIME},
            'environment':environment()}

def predict_bundle(bundle: dict, data: pd.DataFrame) -> tuple[np.ndarray,dict]:
    base=bundle['anchor'].predict_all(data)
    i=bundle['iron'].predict(data,base=base)
    t=bundle['time'].predict(data,base=base)
    result=combine_targets(base['V7A'],i,t)
    validate_predictions(result,len(data))
    return result,base

def write_result(data: pd.DataFrame, pred: np.ndarray, path: Path) -> None:
    validate_predictions(pred,len(data))
    if not data.sample_id.is_unique:raise ValueError('duplicate sample IDs')
    path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame({'sample_id':data.sample_id.to_numpy(),
                  'pred_tap_iron':pred[:,0],
                  'pred_tap_time_len':pred[:,1]}).to_csv(path,index=False,float_format='%.10f')

def load_bundle(model_dir: Path) -> dict:
    manifest=json.loads((model_dir/'manifest.json').read_text(encoding='utf-8'))
    path=model_dir/'pipeline.joblib'
    if sha256(path)!=manifest['pipeline_sha256']:raise ValueError('model checksum mismatch')
    current=environment()
    if current['packages']!=manifest['environment']['packages']:
        raise RuntimeError('dependency versions differ; install the pinned requirements.txt')
    return joblib.load(path)

def main() -> None:
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    train=sub.add_parser('train');train.add_argument('--data-dir',type=Path,required=True)
    train.add_argument('--model-dir',type=Path,required=True)
    pred=sub.add_parser('predict');pred.add_argument('--data-dir',type=Path,required=True)
    pred.add_argument('--model-dir',type=Path,required=True)
    pred.add_argument('--output',type=Path,required=True)
    args=parser.parse_args(); start=time.monotonic()
    if args.command=='train':
        # Only train CSVs are read. Test CSVs are not needed for training.
        data=read_train(args.data_dir)
        args.model_dir.mkdir(parents=True,exist_ok=True)
        if (args.model_dir/'pipeline.joblib').exists():
            raise FileExistsError('Use a new model directory; frozen artifacts are not overwritten')
        bundle=fit_bundle(data)
        path=args.model_dir/'pipeline.joblib';joblib.dump(bundle,path,compress=3)
        manifest={'version':bundle['version'],'status':'candidate_unscored',
                  'pipeline_sha256':sha256(path),'bytes':path.stat().st_size,
                  'environment':environment(),'config':bundle['config'],'seeds':SEEDS,
                  'train_rows':len(data),'train_data_sha256':
                  {p:sha256(args.data_dir/p) for p in ['train_samples.csv','train_features.csv']}}
        (args.model_dir/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        print(json.dumps({'status':'trained','seconds':time.monotonic()-start,**manifest}),flush=True)
    else:
        # Only test features and test IDs are read. No labels/reference predictions.
        data=read_test(args.data_dir);bundle=load_bundle(args.model_dir)
        p,_=predict_bundle(bundle,data);write_result(data,p,args.output)
        print(json.dumps({'status':'predicted','rows':len(data),'seconds':time.monotonic()-start,
                          'result_sha256':sha256(args.output)}),flush=True)
if __name__=='__main__':main()
