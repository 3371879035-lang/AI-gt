"""Authorized short engineering controls of the ACTUAL adapter, not score search."""
import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[key]='1'
import copy,hashlib,json,pickle,time,traceback
from pathlib import Path
import numpy as np
import psutil
import torch
from threadpoolctl import threadpool_limits
from adapter import create,configs,tree_hash
from common import offline
from model import state_hash

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'engineering_actual_gate'
CAP=ROOT.parent/'context_association_risk_v1'
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(name,value):(OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'ACTUAL_GATE_COMPLETED.json').exists():raise ValueError('Do not repeat completed actual gate')
    p=psutil.Process(os.getpid())
    write('ACTUAL_GATE_DRIVER.json',dict(pid=p.pid,created=p.create_time(),exe=p.exe(),cmdline=p.cmdline(),
        source_sha256=sha(__file__),scope='18 actual configs, two engineering updates and exact split resume; no query/outer truth'))
    started=time.monotonic();torch.set_num_threads(1)
    sources={name:sha(ROOT/name) for name in ('model.py','adapter.py','common.py','worker.py','actual_fit_gate.py')}
    session=json.loads((CAP/'SESSION.json').read_text(encoding='utf-8'))
    offline();rows=[];checks=[]
    with threadpool_limits(1):
        for fold in ('dev0','dev1','dev2'):
            packet=Path(session['plans'][fold]['blind_inner'])
            if sha(packet)!=session['plans'][fold]['blind_inner_sha256']:raise ValueError('Actual blind source')
            d=dict(np.load(packet,allow_pickle=False))
            if set(d)!={'fit_x','fit_y','fit_ids','query_x','query_ids'}:raise ValueError('No query truth physical schema')
            if set(d['fit_ids'])&set(d['query_ids']):raise ValueError('Actual FIT/query IDs')
            initial={}
            for config in configs():
                case_started=time.monotonic();cfg=copy.deepcopy(config)
                # Extra observation at 1 is engineering-only; no optimizer graph,
                # lr, target role, sample sequence, max budget, or long rungs change.
                cfg['checkpoints']=[0,1,2]
                tag=fold+'_'+cfg['id'];out=OUT/tag;out.mkdir(parents=True,exist_ok=True)
                x=d['fit_x'].copy();qx=d['query_x'].copy()
                if cfg['origin']=='absolute_time':x[:,23]=np.nan;qx[:,23]=np.nan
                elif cfg['origin']=='dual':x[:,22:]=np.nan;qx[:,22:]=np.nan
                identity=dict(sources=sources,original_packet_sha256=sha(packet),fold=fold,config=cfg,
                    raw_parent_slots_ignored_by_direct_graph=True,seed=20261003,gate_observation_points=[0,1,2])
                before=create(cfg).bind_ids(d['fit_ids'],d['query_ids']).initialize(x,d['fit_y'],20261003)
                init_hash=state_hash(before.net.state_dict());init_keys=before.refresh_keys().clone()
                fit_panel=before.memory_x[:32];fit_ids=before.memory_ids[:32]
                init_value,_=before.predict_values(fit_panel,fit_ids,True)
                if cfg['origin'] in initial and initial[cfg['origin']]!=init_hash:raise ValueError('Paired risk initialization changed')
                initial[cfg['origin']]=init_hash
                full=create(cfg).bind_ids(d['fit_ids'],d['query_ids'])
                full.advance(x,d['fit_y'],2,selection=None,fixed=True,seed=20261003,checkpoint_path=out/'full2.pkl',identity=identity)
                one=create(cfg).bind_ids(d['fit_ids'],d['query_ids'])
                one.advance(x,d['fit_y'],1,selection=None,fixed=True,seed=20261003,checkpoint_path=out/'split1.pkl',identity=identity)
                split=create(cfg).bind_ids(d['fit_ids'],d['query_ids'])
                split.advance(x,d['fit_y'],2,selection=None,fixed=True,seed=20261003,checkpoint_path=out/'split2.pkl',parent_checkpoint=out/'split1.pkl',identity=identity)
                fa=pickle.loads((out/'full2.pkl').read_bytes());sa=pickle.loads((out/'split2.pkl').read_bytes())
                for key in ('optimizer','numpy_rng','torch_rng','completed_steps','parameter_sha256','preprocessing_sha256','optimizer_tree_sha256','rng_tree_sha256'):
                    if tree_hash(fa[key])!=tree_hash(sa[key]):raise ValueError('Actual resume '+key)
                if state_hash(full.net.state_dict())!=state_hash(split.net.state_dict()) or tree_hash(full.curves)!=tree_hash(split.curves) or tree_hash(full.events)!=tree_hash(split.events):raise ValueError('Actual trajectories differ')
                pfull=full.predict(qx,d['query_ids']);psplit=split.predict(qx,d['query_ids'])
                if not np.array_equal(pfull,psplit):raise ValueError('Actual resume output')
                restored=pickle.loads(pickle.dumps(full,protocol=5))
                if not np.array_equal(pfull,restored.predict(qx,d['query_ids'])):raise ValueError('Actual save/load inference')
                if cfg['origin']!='dual' and not np.array_equal(pfull[:,0],qx[:,22]):raise ValueError('Old Iron changed')
                grouped=np.concatenate([full.predict(qx[:131],d['query_ids'][:131]),full.predict(qx[131:],d['query_ids'][131:])])
                if not np.allclose(pfull,grouped,rtol=1e-7,atol=1e-5):raise ValueError('Query grouping')
                if cfg['origin']!='time':
                    changed=qx.copy()
                    if cfg['origin']=='absolute_time':changed[:,23]=1e10
                    else:changed[:,22:]=1e10
                    if not np.array_equal(pfull,full.predict(changed,d['query_ids'])):raise ValueError('Direct reads parent slots')
                keys=full.refresh_keys();value,_=full.predict_values(fit_panel,fit_ids,True)
                motion=float((keys.double()-init_keys.double()).square().mean().sqrt())
                row=dict(fold=fold,config=config,gate_only_observation_points=[0,1,2],original_packet=str(packet),packet_sha256=sha(packet),
                    source_bindings=sources,fit_rows=len(d['fit_x']),label_free_query_rows=len(d['query_x']),
                    initial_parameter_sha256=init_hash,actual_parameter_sha256=state_hash(full.net.state_dict()),
                    full2_vs1_plus_resume1_model_AdamW_NumPy_Torch_RNG_CURVES_STAGES_prediction_exact=True,
                    actual_AdamW_steps=sorted({int(a['step']) for a in fa['optimizer']['state'].values()}),
                    same_batch_save_load_exact=True,old_Iron_exact=cfg['origin']!='dual',
                    raw_direct_parent_NaN_slots_ignored=cfg['origin']!='time',
                    query_group_max_absolute_difference=float(np.max(np.abs(pfull-grouped))),
                    actual_key_motion_RMS=motion,FIT_literal_value_motion_RMS=float(np.mean((value-init_value)**2)**.5),
                    actual_gradient_norms=[e['gradient_norm'] for e in full.events],
                    actual_wholeFIT_key_SD=[r['wholeFIT_key_SD'] for r in full.curves],
                    correct_episode_risk=[e['FIT_risk'] for e in full.events],
                    kernel_MAE_diagnostic_not_RNC_optimizer=[e['FIT_kernel_MAE'] for e in full.events],
                    physical_querytruth_absent=True,official_effectiveness_claim=False,
                    elapsed_seconds=time.monotonic()-case_started,
                    private_checkpoint_paths={name:str(out/name) for name in ('full2.pkl','split1.pkl','split2.pkl')},
                    private_checkpoint_hashes={name:sha(out/name) for name in ('full2.pkl','split1.pkl','split2.pkl')})
                if motion<=0 or not all(g>0 and np.isfinite(g) for g in row['actual_gradient_norms']):raise ValueError('No actual feature gradient/motion')
                rows.append(row)
                write('ACTUAL_GATE_PROGRESS.json',dict(completed_cases=len(rows),required_cases=18,last_case=tag,elapsed_seconds=time.monotonic()-started))
                print(tag+' passed '+str(round(row['elapsed_seconds'],2))+'s',flush=True)
    report=dict(schema='actual_rank_geometry_adapter_engineering_gate_v1',passed=True,sources=sources,rows=rows,
        counts=dict(configs=18,full_chain_updates=36,split_resume_chain_updates=36,official_effectiveness_training=False),
        no_query_or_outer_truth_opened=True,no_original689_or_official_score=True,
        source_worker_physically_five_key_label_blind_packet=True,
        warm_two_update_check_not_generalization_evidence=True,elapsed_seconds=time.monotonic()-started)
    write('ACTUAL_FIT_GATE.json',report)
    write('ACTUAL_GATE_COMPLETED.json',dict(passed=True,cases=18,aggregate_sha256=sha(OUT/'ACTUAL_FIT_GATE.json'),sources=sources,
        optimizer_updates_per_full_chain=2,actual_split_resume_engineering_only=True))
    print(json.dumps(dict(passed=True,cases=18,seconds=report['elapsed_seconds'])))

if __name__=='__main__':
    try:main()
    except Exception:
        if OUT.exists():write('ACTUAL_GATE_FAILED.json',dict(traceback=traceback.format_exc()))
        raise
