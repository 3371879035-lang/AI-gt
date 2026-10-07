"""Fit one frozen recipe in an isolated process and export real parameters."""
from pathlib import Path
import os,sys,json,hashlib,importlib.util,time
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import numpy as np
import torch
ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]
def main():
    j=json.loads(Path(sys.argv[1]).read_text('utf-8'));start=time.monotonic()
    sys.path.insert(0,str(ROOT/'source'))
    d=__import__(Path(j['module']).stem)
    with np.load(REPO/'research/overnight_20260930/data/dataset.npz') as z:
        x,y,names=z['X'],z['y'],z['names'].tolist()
    # The query reader explicitly rejects label columns.
    p=REPO/'research/overnight_20260930/canonical_source/runtime.py'
    spec=importlib.util.spec_from_file_location('candidate_t2_runtime',p);rt=importlib.util.module_from_spec(spec);spec.loader.exec_module(rt)
    full=REPO/'research/t2_full_reproduction_20260930/clean_room_final/T2_model_reproduction'
    query=rt.read_frame(full/'data','test')
    pred,meta=d.fit_predict(j['recipe'],x,y,query[names].to_numpy(float),seed=j['seed'],feature_names=names)
    checkpoint=d.EXPORTED_CHECKPOINT
    checkpoint.update(module=j['module'],source_sha256=hashlib.sha256((ROOT/'source'/j['module']).read_bytes()).hexdigest())
    target=ROOT/'models'/f'{j["id"]}.pt';target.parent.mkdir(exist_ok=True)
    torch.save(checkpoint,target)
    summary={k:meta[k] for k in ('recipe','seed','selected_epochs','actual_epochs','curve','train_rows','fitted_state_sha256','training_data_sha256','evaluation_labels_used','evaluation_features_used_for_fitting','runtime_seconds')}
    summary['inner']={k:meta['inner'][k] for k in ('selected_epochs','actual_epochs','curve','best_inner_stop_normalized_mae')}
    summary.update(id=j['id'],parameters_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),duration_seconds=time.monotonic()-start)
    (ROOT/'fit_reports').mkdir(exist_ok=True)
    (ROOT/'fit_reports'/f'{j["id"]}.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    np.save(ROOT/'fit_reports'/f'{j["id"]}_initial_prediction.npy',pred[:,1])
    print(json.dumps({'id':j['id'],'selected_epochs':meta['selected_epochs'],'seconds':summary['duration_seconds']},ensure_ascii=False),flush=True)

if __name__=='__main__':main()
