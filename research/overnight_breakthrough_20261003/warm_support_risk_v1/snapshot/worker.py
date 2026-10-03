"""One strictly resumed warm chain; own-inner truth is physically external."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,pickle,time,traceback
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from common import read,write,sha,offline
from resource_gate import identity
from adapter import create
from model import state_hash
def require(v,m):
    if not v:raise ValueError(m)
def run(path):
    j=read(path);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    require(not(out/'RESULT.json').exists() and not(out/'FAILED.json').exists(),'Never repeat a recorded completed segment')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);write(out/'WORKER_DRIVER.json',identity());started=time.monotonic()
    try:
        require(not any('truth' in k or 'selection' in k for k in j),'Physical worker job has no query truth metadata')
        require(0<=j['target_steps']<=j['additional_budget'],'Root cost-bound additional-update budget')
        for n,h in j['sources'].items():require(sha(Path(__file__).parent/n)==h,'New frozen source '+n)
        require(sha(j['data'])==j['data_sha256'],'Actual lawful blind packet bytes')
        d=dict(np.load(j['data'],allow_pickle=False));require(set(d)=={'fit_x','fit_y','fit_ids','query_x','query_ids'} and not(set(d['fit_ids'])&set(d['query_ids'])),'Physical five-key roles')
        require(np.isnan(d['fit_x'][:,23]).all() and np.isnan(d['query_x'][:,23]).all(),'Independent raw Time parent absent')
        w=j['warm_parent'];pr=read(w['source_result']);require(sha(w['source_result'])==w['source_RESULT_sha256'],'Actual preselected parent RESULT')
        require(pr['sources']==w['sources'] and pr['completed_steps']==w['base_step'] and pr['data_sha256']==j['data_sha256'] and pr['stage']==j['stage']=='inner' and pr['fold']==j['fold'],'Legal same-FIT selected RNC parent')
        require(pr['config']['origin']=='absolute_time' and pr['config']['risk']=='rnc','Declared RNC to literal MAE migration')
        for n,h in w['sources'].items():require(sha(Path(w['source_snapshot'])/n)==h,'Historical immutable parent source '+n)
        require(sha(w['checkpoint'])==w['checkpoint_sha256']==pr['checkpoint_sha256'],'Actual old optimizer/RNG capsule')
        if j.get('parent_checkpoint'):require(sha(j['parent_checkpoint'])==j['parent_checkpoint_sha256'],'Actual new-risk resume checkpoint hash')
        offline()
        with threadpool_limits(1):
            m=create(j['config']).bind_ids(d['fit_ids'],d['query_ids']);bind=dict(data_sha256=j['data_sha256'],sources=j['sources'],stage=j['stage'],fold=j['fold'],config=j['config'],seed=j['seed'],warm_parent_RESULT_sha256=w['source_RESULT_sha256'],base_RNC_step=w['base_step'])
            history=m.advance(d['fit_x'],d['fit_y'],j['target_steps'],selection=None,fixed=True,seed=j['seed'],checkpoint_path=out/'checkpoint.pkl',parent_checkpoint=j.get('parent_checkpoint'),identity=bind,warm_parent=w,
                progress=lambda model:write(out/'PROGRESS.json',dict(id=j['id'],base_RNC_step=model.base_RNC_step,additional_MAE_steps=model.additional_MAE_steps,last_complete_FIT_curve=model.curves[-1],query_truth_physically_absent=True)))
            prediction=m.predict(d['query_x'],d['query_ids']);mp=out/'model.pkl';mp.write_bytes(pickle.dumps(m,protocol=5));restored=pickle.loads(mp.read_bytes())
            require(np.array_equal(prediction,restored.predict(d['query_x'],d['query_ids'])),'Saved trained model prediction exact')
            require(np.array_equal(prediction[:,0],d['query_x'][:,22]),'Frozen oldIron exact')
            if j['target_steps']==0:
                require(sha(w['prediction'])==w['prediction_sha256'],'Actual selected parent prediction hash');old=np.load(w['prediction'],allow_pickle=False)
                require(np.array_equal(old['query_ids'],d['query_ids']) and np.array_equal(old['prediction'],prediction),'Zero-update migration preserves original full prediction')
            np.savez_compressed(out/'prediction.npz',prediction=prediction,query_ids=d['query_ids'])
        write(out/'CURVES.json',history['curves']);write(out/'STAGES.json',history['stage_events']);pk=pickle.loads((out/'checkpoint.pkl').read_bytes())
        result=dict(id=j['id'],stage=j['stage'],fold=j['fold'],config=j['config'],base_RNC_step=m.base_RNC_step,additional_MAE_steps=m.additional_MAE_steps,completed_steps=m.additional_MAE_steps,steps=m.additional_MAE_steps,target_steps=j['target_steps'],
            sources=j['sources'],data_sha256=j['data_sha256'],seed=j['seed'],warm_parent=w,warm_parent_RESULT_sha256=w['source_RESULT_sha256'],risk_transition='RNC_to_literal_MAE_preserved_AdamW_and_RNG',fit_rows=len(d['fit_x']),query_rows=len(d['query_x']),
            model_sha256=sha(mp),checkpoint_path=str(out/'checkpoint.pkl'),checkpoint_sha256=sha(out/'checkpoint.pkl'),prediction_sha256=sha(out/'prediction.npz'),curves_sha256=sha(out/'CURVES.json'),stage_events_sha256=sha(out/'STAGES.json'),
            latest_parameter_sha256=state_hash(m.net.state_dict()),preprocessing_sha256=m.pre.digest(),optimizer_tree_sha256=pk['optimizer_tree_sha256'],rng_tree_sha256=pk['rng_tree_sha256'],latest_fit_metrics=history['curves'][-1]['training'],
            worker_query_truth_physically_absent=True,query_labels_in_optimizer=False,external_checkpoint_selection=True,prediction_branch='literal_lawful_FIT_values',FIT_RNC_or_MAE_not_external_reward=True,old_Iron_exact=True,
            save_load_exact=True,CPU_only=True,resource_threads=1,network_blocked=True,official_score_used=False,elapsed_seconds=time.monotonic()-started)
        write(out/'RESULT.json',result);print(j['id']+' completed additional '+str(j['target_steps']),flush=True)
    except Exception:write(out/'FAILED.json',dict(id=j['id'],traceback=traceback.format_exc()));raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
