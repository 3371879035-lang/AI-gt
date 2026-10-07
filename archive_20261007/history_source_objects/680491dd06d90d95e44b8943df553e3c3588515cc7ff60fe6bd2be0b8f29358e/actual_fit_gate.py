"""Prepared source only until root review; 3paired x2encoder x2 FIT updates."""
from pathlib import Path
import copy,hashlib,json,pickle,time,traceback
BASE=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
def main():
    import psutil
    process=psutil.Process();ident=dict(pid=process.pid,created=process.create_time(),exe=process.exe(),cmdline=process.cmdline())
    source_hashes={n:sha(BASE/n) for n in ('model.py','canonical_adapter.py','adapter.py','common.py','test_model.py','actual_fit_gate.py')}
    dump(BASE/'ACTUAL_FIT_GATE_DRIVER.json',dict(identity=ident,source_hashes=source_hashes))
    import numpy as np,torch
    import adapter as a
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    tests=json.loads((BASE/'MODEL_TESTS.json').read_text(encoding='utf-8'));a.need(tests['passed'] and all(tests['source_hashes'][n]==source_hashes[n] for n in tests['source_hashes']),'Final mathematical/source gate exact')
    session_path=BASE.parent/'warm_support_risk_v1'/'SESSION.json';session=json.loads(session_path.read_text(encoding='utf-8'))
    cfg=a.configs()[0];records=[];started=time.perf_counter()
    for fold in ('dev0','dev1','dev2'):
        ref=session['plans'][fold]['origin_packets']['absolute_time'];path=Path(ref['path']);a.need(sha(path)==ref['sha256'],'Actual source-bound raw22 lawful sameFIT packet')
        with np.load(path,allow_pickle=False) as d:
            a.need(set(d.files)=={'fit_x','fit_y','fit_ids','query_x','query_ids'},'Physical heldoutquerytruth absence')
            x,y,ids,qx,qids=[d[k].copy() for k in ('fit_x','fit_y','fit_ids','query_x','query_ids')]
        out=BASE/'actual_fit_engineering'/fold;out.mkdir(parents=True,exist_ok=True)
        binding=dict(source_hashes={n:source_hashes[n] for n in ('model.py','canonical_adapter.py','adapter.py','common.py')},data_sha256=ref['sha256'],config=cfg,fold=fold,seed=20261003)
        m=a.create(cfg).bind_ids(ids,qids);t0=time.perf_counter();m.advance(x,y,0,checkpoint_path=out/'point0.pkl',identity=binding)
        initsec=time.perf_counter()-t0;summary0=m.state_summary();p0=m.predict_branches(qx,qids)
        control=.5*m.encoders[0].predict(qx,qids)+.5*m.encoders[1].predict(qx,qids)
        a.need(np.array_equal(p0['self'],control),'Actual canonical self decoder sameencoderbitexact')
        a.need(all(np.array_equal(p[:,0],qx[:,22]) for p in p0.values()),'Frozen lawfulIronexact')
        t1=time.perf_counter();m.advance(x,y,2,parent_checkpoint=out/'point0.pkl',checkpoint_path=out/'point2.pkl',identity=binding)
        sec=time.perf_counter()-t1;summary2=m.state_summary();saved=pickle.loads((out/'point2.pkl').read_bytes())['model'];pred=m.predict_branches(qx,qids)
        a.need(m.total_optimizer_updates==4 and m.completed_steps==2 and summary0['parameter_sha256']!=summary2['parameter_sha256'],'Two cold actualencoders each2 RNCupdates')
        a.need(all(np.array_equal(saved.predict_branches(qx,qids)[k],pred[k]) and np.array_equal(pred[k][:,0],qx[:,22]) for k in ('self','disjoint')),'Save-loadbranches/oldIronexact')
        mem=process.memory_info();row=dict(fold=fold,data_sha256=ref['sha256'],FIT_rows=len(x),role_counts=[len(i) for i in m.role_ids],unused_odd_rows=len(m.dropped_ids),
            paired_logical_steps=2,actual_encoder_updates=4,initialization_seconds=initsec,actual_two_logical_steps_with_diagnostic_and_save_seconds=sec,
            conservative_seconds_per_logical_update=sec/2,peak_working_set_bytes=getattr(mem,'peak_wset',None),rss_bytes=mem.rss,
            own_role_gradients=[dict(role=b,gradient_norms=[e['gradient_norm'] for e in model.events],preprocessing_sha256=model.pre.digest(),unit_bound_own_role=True) for b,model in enumerate(m.encoders)],
            point0_state_summary=summary0,point2_state_summary=summary2,role_partition_sha256=summary2['role_partition_sha256'],point0_self_canonical_decoder_bitexact=True,
            oldIron_exact=True,other_role_labels_only_literal_response=True,saved_two_branches_exact=True,query_truth_read=False,owninner_or_outer_score_computed=False)
        dump(out/'ENGINEERING_RECEIPT.json',row);records.append(row)
    r=dict(passed=True,source_hashes=source_hashes,driver_identity=ident,records=records,folds=records,paired_models=3,cold_encoders=6,
        optimizer_updates_engineering_only=12,query_labels_read=False,owninner_or_outer_metrics_computed=False,old_RNC_parent_weights_loaded=False,
        elapsed_seconds=time.perf_counter()-started,conservative_seconds_per_logical_update=max(v['conservative_seconds_per_logical_update'] for v in records),
        original_source_SESSION_sha256=sha(session_path),model_tests_sha256=sha(BASE/'MODEL_TESTS.json'),source_frozen=False,long_training_started=False,
        statement='KnownV36 label-role transfer to RNC literal-value kernel, not new algorithm; engineering only')
    dump(BASE/'ACTUAL_FIT_GATE.json',r);print(json.dumps(dict(passed=True,actual_encoder_updates=12,elapsed_seconds=r['elapsed_seconds'],cost=[dict(fold=q['fold'],conservative_seconds_per_logical_update=q['conservative_seconds_per_logical_update'],peak_working_set_bytes=q['peak_working_set_bytes']) for q in records],source_hashes=source_hashes)))
if __name__=='__main__':
    try:main()
    except Exception:dump(BASE/'ACTUAL_FIT_GATE_FAILED.json',dict(passed=False,traceback=traceback.format_exc()));raise
