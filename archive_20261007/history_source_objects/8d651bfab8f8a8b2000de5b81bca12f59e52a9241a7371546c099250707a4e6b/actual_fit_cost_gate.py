"""Exactly six source-bound warm arms x two FIT engineering updates.

Only physically unlabelled five-key packets; no own-inner metric/truth, outer,
original689 or official feedback. Existing saved prediction is point0 control.
"""
from pathlib import Path
import copy,gc,hashlib,json,os,pickle,time,traceback
BASE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    import psutil
    proc=psutil.Process();ident=dict(pid=proc.pid,created=proc.create_time(),exe=proc.exe(),cmdline=proc.cmdline())
    sources={n:sha(BASE/n) for n in ('model.py','adapter.py','test_warm_adapter.py','actual_fit_cost_gate.py')}
    dump(BASE/'ACTUAL_FIT_GATE_DRIVER.json',dict(identity=ident,source_hashes=sources))
    import numpy as np,torch
    import adapter as a
    from model import state_hash
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    tests=json.loads((BASE/'MODEL_TESTS.json').read_text(encoding='utf-8'))
    a.need(tests['passed'] and all(tests['source_hashes'][n]==sources[n] for n in ('model.py','adapter.py','test_warm_adapter.py')),'Bounded toy gate source exact')
    proposal=BASE.parent/'frozen_geometry_response_v1'/'PROPOSAL.json';p=json.loads(proposal.read_text(encoding='utf-8'))
    draft=BASE.parent/'rank_geometry_recovery_v1'/'SUPPORT_SCALE_RISK_CAUSAL_DRAFT.json'
    records=[];started=time.perf_counter();original={}
    def mem():
        z=proc.memory_info();return dict(rss_bytes=z.rss,peak_working_set_bytes=getattr(z,'peak_wset',None),private_bytes=getattr(z,'private',None))
    for g in p['geometries']:
        fold=g['fold'];data=Path(g['data']);a.need(sha(data)==g['data_sha256'],'Frozen five-key lawful packet')
        with np.load(data,allow_pickle=False) as packet:
            a.need(set(packet.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Physical querytruth absence')
            x,y,fids,qx,qids=[packet[k].copy() for k in ('fit_x','fit_y','fit_ids','query_x','query_ids')]
        parent={k:copy.deepcopy(g[k]) for k in ('source_result','source_RESULT_sha256','source_snapshot','checkpoint','checkpoint_sha256','model','model_sha256','data_sha256')}
        parent['sources']=g['source_hashes'];parent['base_step']=g['encoder_step']
        for key in ('source_result','checkpoint','model'):original[parent[key]]=sha(parent[key])
        a.need(sha(g['prediction'])==g['prediction_sha256'],'Actual fixed decoder prediction control')
        with np.load(g['prediction'],allow_pickle=False) as pp:
            a.need(set(pp.files)=={'prediction','query_ids'},'Saved predictions contain no label field')
            oldpred,oldids=pp['prediction'].copy(),pp['query_ids'].copy()
        a.need(np.array_equal(oldids,qids),'Point0 actual query IDs')
        fold_rows=[]
        for cfg in a.configs():
            out=BASE/'actual_fit_engineering'/fold/cfg['id'];out.mkdir(parents=True,exist_ok=True)
            binding=dict(source_hashes={n:sources[n] for n in ('model.py','adapter.py')},data_sha256=g['data_sha256'],config=cfg,fold=fold,seed=20261003,warm_checkpoint_sha256=g['checkpoint_sha256'])
            m=a.create(cfg).bind_ids(fids,qids);before=mem();t0=time.perf_counter()
            zero=out/'point0.pkl';m.advance(x,y,0,checkpoint_path=zero,identity=binding,warm_parent=parent)
            zero_seconds=time.perf_counter()-t0;pred0=m.predict(qx,qids)
            a.need(np.array_equal(pred0,oldpred) and np.array_equal(pred0[:,0],qx[:,22]),'Same canonical geometry/decoder point0/oldIron byteexact')
            zero_packet=pickle.loads(zero.read_bytes())
            a.need(zero_packet['parameter_sha256']==g['parameter_sha256'] and zero_packet['preprocessing_sha256']==g['preprocessing_sha256'],'Initial actual model/statistics exact')
            start=time.perf_counter();final=out/'point2.pkl'
            h=m.advance(x,y,2,parent_checkpoint=zero,checkpoint_path=final,identity=binding,warm_parent=parent)
            elapsed=time.perf_counter()-start;after=mem();cp=pickle.loads(final.read_bytes());steps=a.optimizer_steps(cp['optimizer'])
            a.need(steps['min']==steps['max']==g['encoder_step']+2,'Inherited actualAdamW moments step advances only2')
            a.need(cp['parameter_sha256']!=zero_packet['parameter_sha256'] and all(e['query_key_gradient_norm']>0 and e['support_key_gradient_norm']>0 for e in m.events),'Actual functions/query/support gradients move')
            pred2=m.predict(qx,qids);a.need(np.array_equal(pred2[:,0],qx[:,22]) and np.isfinite(pred2).all(),'Unlabelled inference and preservedIron')
            reread=pickle.loads(final.read_bytes())['model'];a.need(np.array_equal(reread.predict(qx,qids),pred2),'Offline saved inference exact')
            row=dict(cfgid=cfg['id'],config=cfg,fold=fold,fit_rows=len(x),query_rows=len(qx),base_RNC_step=g['encoder_step'],additional_MAE_steps=2,total_parameter_updates=g['encoder_step']+2,
                source_RESULT_sha256=g['source_RESULT_sha256'],parent_checkpoint_sha256=g['checkpoint_sha256'],parent_model_sha256=g['model_sha256'],data_sha256=g['data_sha256'],
                initialization_seconds=zero_seconds,elapsed_two_updates_with_checkpoint_seconds=elapsed,per_update_seconds=h['engineering_update_seconds'],
                seconds_per_update=float(np.mean(h['engineering_update_seconds'])),total_seconds_per_update_including_checkpoint=elapsed/2,
                memory_before=before,memory_after=after,point0_prediction_byteexact=True,point0_transition=m.curves[0]['transition_receipt'],
                point0_checkpoint_sha256=sha(zero),final_checkpoint_sha256=sha(final),final_parameter_sha256=cp['parameter_sha256'],final_optimizer_tree_sha256=cp['optimizer_tree_sha256'],final_rng_tree_sha256=cp['rng_tree_sha256'],
                final_actual_AdamW_steps=steps,query_ID_schedule=[e['query_ID_sha256'] for e in m.events],support_rows=[e['support_rows'] for e in m.events],
                query_key_gradient_norm=[e['query_key_gradient_norm'] for e in m.events],support_key_gradient_norm=[e['support_key_gradient_norm'] for e in m.events],
                full_support_gradients_not_detached=True,source_data_roles_unchanged=True,query_labels_read=False,optimizer_updates_engineering_only=2)
            dump(out/'ENGINEERING_RECEIPT.json',row);fold_rows.append(row);records.append(row)
            del m,reread,cp,zero_packet;gc.collect()
        a.need(fold_rows[0]['query_ID_schedule']==fold_rows[1]['query_ID_schedule'] and fold_rows[0]['final_rng_tree_sha256']==fold_rows[1]['final_rng_tree_sha256'],'Matched actual Q32 and RNG sequence botharms')
    a.need(all(sha(k)==v for k,v in original.items()),'Original source parents bytes unchanged')
    receipt=dict(passed=True,source_hashes=sources,records=records,configs=a.configs(),driver_identity=ident,elapsed_seconds=time.perf_counter()-started,
        proposal_sha256=sha(proposal),support_risk_draft_sha256=sha(draft),model_tests_sha256=sha(BASE/'MODEL_TESTS.json'),
        optimizer_updates_engineering_only=12,actual_heads=6,query_labels_read=False,owninner_or_outer_metrics_computed=False,
        existing_original_299_trajectories_rebuilt=False,parent_sources_models_checkpoints_unchanged=True,
        not_frozen_or_long_training=True,cost_scope='two actual FIT updates per arm; wall timing CPU contention dependent; inference/checkpoint overhead separate')
    dump(BASE/'ACTUAL_FIT_COST_GATE.json',receipt);dump(BASE/'ACTUAL_FIT_GATE.json',receipt)
    print(json.dumps(dict(passed=True,updates=12,elapsed_seconds=receipt['elapsed_seconds'],timings=[dict(fold=r['fold'],cfgid=r['cfgid'],seconds_per_update=r['seconds_per_update'],peak_working_set_bytes=r['memory_after']['peak_working_set_bytes']) for r in records],source_hashes=sources)))
if __name__=='__main__':
    try:main()
    except Exception:
        dump(BASE/'ACTUAL_FIT_COST_GATE_FAILED.json',dict(passed=False,traceback=traceback.format_exc(),source_hashes={n:sha(BASE/n) for n in ('model.py','adapter.py','test_warm_adapter.py','actual_fit_cost_gate.py')}));raise
