"""One logical cold A/E pair; query truth and checkpoint selection external."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import argparse,pickle,time,traceback
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from common import read,write,sha,offline
from resource_gate import identity
from adapter import create

def require(v,m):
    if not v:raise ValueError(m)

def run(path):
    j=read(path);out=Path(j['out']);out.mkdir(parents=True,exist_ok=True)
    require(not(out/'RESULT.json').exists() and not(out/'FAILED.json').exists(),'Never repeat a completed logical segment')
    fd=os.open(out/'RUN.lock',os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.close(fd);write(out/'WORKER_DRIVER.json',identity());started=time.monotonic()
    try:
        require(not any('truth' in k or 'selection' in k for k in j),'Physical worker job has no query-truth metadata')
        require(0<=j['target_steps']<=j['encoder_budget']<=8192,'Fixed per-encoder finite budget')
        for n,h in j['sources'].items():require(sha(Path(__file__).parent/n)==h,'Frozen pair source '+n)
        require(sha(j['data'])==j['data_sha256'],'Lawful blind packet bytes')
        d=dict(np.load(j['data'],allow_pickle=False));require(set(d)=={'fit_x','fit_y','fit_ids','query_x','query_ids'} and not(set(d['fit_ids'])&set(d['query_ids'])),'Physical five-key roles')
        require(np.isnan(d['fit_x'][:,23]).all() and np.isnan(d['query_x'][:,23]).all(),'Independent raw Time parent absent')
        require(not j.get('warm_parent'),'Cold roles never inherit an encoder that has seen E labels')
        if j.get('parent_checkpoint'):require(sha(j['parent_checkpoint'])==j['parent_checkpoint_sha256'],'Strict actual pair resume hash')
        offline()
        with threadpool_limits(1):
            m=create(j['config']).bind_ids(d['fit_ids'],d['query_ids']);bind=dict(data_sha256=j['data_sha256'],sources=j['sources'],stage=j['stage'],fold=j['fold'],config=j['config'],seed=j['seed'])
            history=m.advance(d['fit_x'],d['fit_y'],j['target_steps'],selection=None,fixed=True,seed=j['seed'],checkpoint_path=out/'checkpoint.pkl',parent_checkpoint=j.get('parent_checkpoint'),identity=bind,
                progress=lambda pair:write(out/'PROGRESS.json',dict(id=j['id'],per_encoder_steps=pair.completed_steps,total_encoder_optimizer_updates=2*pair.completed_steps,last_complete_FIT_curve=pair.curves[-1],query_truth_physically_absent=True)))
            branches=m.predict_branches(d['query_x'],d['query_ids']);require(set(branches)=={'disjoint','self'},'Fixed two-branch contract')
            mp=out/'model.pkl';mp.write_bytes(pickle.dumps(m,protocol=5));restored=pickle.loads(mp.read_bytes());again=restored.predict_branches(d['query_x'],d['query_ids'])
            for name,prediction in branches.items():
                require(prediction.shape==(len(d['query_ids']),2) and np.isfinite(prediction).all() and (prediction>0).all(),'Finite physical pair prediction '+name)
                require(np.array_equal(prediction,again[name]),'Saved pair fresh-load prediction exact '+name)
                require(np.array_equal(prediction[:,0],d['query_x'][:,22]),'Old Iron exact '+name)
            np.savez_compressed(out/'prediction.npz',prediction=branches['disjoint'],prediction_self=branches['self'],query_ids=d['query_ids'])
        write(out/'CURVES.json',history['curves']);write(out/'STAGES.json',history['stage_events']);summary=m.state_summary()
        require(m.completed_steps==j['target_steps'],'Both cold encoders finished the same requested step')
        result=dict(id=j['id'],stage=j['stage'],fold=j['fold'],config=j['config'],completed_steps=m.completed_steps,steps=m.completed_steps,target_steps=j['target_steps'],per_encoder_steps=m.completed_steps,total_encoder_optimizer_updates=2*m.completed_steps,
            sources=j['sources'],data_sha256=j['data_sha256'],seed=j['seed'],cold_role_encoders=True,fit_rows=len(d['fit_x']),query_rows=len(d['query_x']),model_sha256=sha(mp),checkpoint_path=str(out/'checkpoint.pkl'),checkpoint_sha256=sha(out/'checkpoint.pkl'),prediction_sha256=sha(out/'prediction.npz'),curves_sha256=sha(out/'CURVES.json'),stage_events_sha256=sha(out/'STAGES.json'),
            state_summary=summary,latest_parameter_sha256=summary['parameter_sha256'],preprocessing_sha256=summary['preprocessing_sha256'],optimizer_tree_sha256=summary['optimizer_tree_sha256'],rng_tree_sha256=summary['rng_tree_sha256'],role_partition_sha256=summary['role_partition_sha256'],latest_fit_metrics=history['curves'][-1].get('training',{}),
            worker_query_truth_physically_absent=True,query_labels_in_optimizer=False,external_checkpoint_selection=True,prediction_branch='fixed_disjoint_role_swap_average',paired_self_branch='fixed_self_role_swap_average',self_branch_used_for_reward=False,old_Iron_exact=True,save_load_exact=True,CPU_only=True,resource_threads=1,network_blocked=True,official_score_used=False,elapsed_seconds=time.monotonic()-started)
        write(out/'RESULT.json',result);print(j['id']+' completed pair '+str(j['target_steps']),flush=True)
    except Exception:write(out/'FAILED.json',dict(id=j['id'],traceback=traceback.format_exc()));raise
    finally:(out/'RUN.lock').unlink(missing_ok=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);run(p.parse_args().job)
