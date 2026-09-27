"""Export an explicitly selected research recipe, never update the official pointer."""
import argparse
from pathlib import Path
import numpy as np
import joblib
from run import HERE, CHAMPION, ALL_FEATURES, TARGETS, read_train, read, write, sha, map_prediction,source_hashes
from core import read_test
from v20y_model import export
from learners import fit_predict

def build(run_dir,node_id,destination):
    run_dir=Path(run_dir);destination=Path(destination)
    if destination.exists():raise FileExistsError(destination)
    if source_hashes()!=read(run_dir/'SOURCE_HASHES.json'):raise ValueError('Frozen source mismatch')
    nodes=read(run_dir/'REAL_HISTORY.json');n=next(n for n in nodes if n['id']==node_id)
    if n['status']!='completed':raise ValueError('Cannot export failed recipe')
    train=read_train(CHAMPION/'data');test=read_test(CHAMPION/'data')
    raw,meta=fit_predict(n['recipe'],train[ALL_FEATURES].to_numpy(float),train[TARGETS].to_numpy(float),
                        test[ALL_FEATURES].to_numpy(float),seed=n['seed'],feature_names=ALL_FEATURES)
    model_path=CHAMPION/'models'/'pipeline.joblib'
    if sha(model_path)!=read(CHAMPION/'models'/'TRAIN.json')['model_sha256']:raise ValueError('Champion model hash')
    base=joblib.load(model_path).predict(test)
    pred=map_prediction(base,raw,n['recipe'])
    identity=export(test.sample_id.astype(str).tolist(),pred,destination)
    report={'official_score':None,'status':'research_candidate_unscored','source_node':node_id,
        'recipe':n['recipe'],'seed':n['seed'],'development_outcome':n['outcome'],'learner':meta,
        'source_hashes':source_hashes(),'artifacts':identity,'prediction_from_features':True}
    write(destination/'CANDIDATE.json',report)
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-dir',type=Path,default=HERE/'runs'/'cpu_v2_01')
    p.add_argument('--node',required=True);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();print(build(a.run_dir,a.node,a.out))
