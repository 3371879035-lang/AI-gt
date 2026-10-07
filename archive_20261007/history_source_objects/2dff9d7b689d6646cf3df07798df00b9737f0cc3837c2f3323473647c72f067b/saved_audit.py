"""Fresh zero-update decode of all warm adaptation states; query features here only."""
import argparse
from pathlib import Path
import research_worker as worker

def audit(request_path,request_sha,freeze_path=None,freeze_sha=None,engineering=False):
    request=worker.read(request_path,request_sha)
    worker.require(set(request)=={'schema','intent','worker_receipt','output_dir'} and request['schema']=='warm_adaptation_saved_audit_request_v1','Exact saved audit request')
    ctx=worker.context(request['intent']['path'],request['intent']['sha256'],freeze_path,freeze_sha,engineering=engineering,entry='saved_audit.py',audit=True)
    ctx=worker.data(worker.runtime(ctx));i=ctx['intent'];torch=ctx['torch'];np=ctx['np'];e=ctx['modules']['adaptation_engine']
    receipt=worker.read(request['worker_receipt']['path'],request['worker_receipt']['sha256'])
    worker.require(receipt['intent_sha256']==ctx['intent_sha256'] and receipt['study_binding']==ctx['binding'] and receipt['scope_binding']==i['scope_binding'],'Actual saved receipt binding')
    worker.require(receipt['query_features_physically_absent'] and receipt['query_truth_physically_absent'] and receipt['prediction'] is None and receipt['score'] is None,'No query-derived training artifact')
    if not engineering:ctx['modules']['control_schema'].validate_worker_receipt(i,receipt)
    worker.require([r['step'] for r in receipt['checkpoint_records']]==i['checkpoint_points'],'Audit all fixed points, including initial0')
    out=Path(request['output_dir']);worker.require(out.is_absolute() and not out.exists() and not out.resolve().is_relative_to(ctx['cap'].resolve()),'Unique audit output outside capsule')
    if ctx['freeze'] is not None:worker.require(out.resolve().is_relative_to(Path(ctx['freeze']['runtime_output_root']).resolve()),'Own audit root')
    out.mkdir(parents=True,exist_ok=False)
    worker.write_new(out/'IDENTITY.json',dict(identity=ctx['identity'],request_sha256=request_sha,optimizer_updates=0))
    original_step=torch.optim.AdamW.step;original_backward=torch.Tensor.backward
    def forbidden(*args,**kwargs):raise RuntimeError('Saved audit cannot update or backpropagate')
    torch.optim.AdamW.step=forbidden;torch.Tensor.backward=forbidden
    checked=[];max_group_difference=0.;query=ctx['packets']['query'];q=query['raw_query_x22'].to(ctx['device'])
    try:
        for point in receipt['checkpoint_records']:
            cp=point['checkpoint'];worker.require(worker.sha(cp['path'])==cp['sha256'],'Saved physical checkpoint bytes')
            state=torch.load(cp['path'],map_location='cpu',weights_only=False)
            worker.require(e.tree_hash(state)==cp['complete_state_sha256'] and state['session']['step']==point['step'],'Saved point complete state/clock')
            session=worker.construct(ctx,state)
            before=e.tree_hash(worker.envelope(ctx,session,state['trace']))
            worker.require(before==cp['complete_state_sha256'],'Full model/reference/optimizer/allRNG/runtime restore exact')
            decoded,statistics=worker.decode_FIT(ctx,session)
            worker.require(worker.sha(point['FIT_decode']['path'])==point['FIT_decode']['sha256'],'FIT saved prediction bytes')
            with np.load(point['FIT_decode']['path'],allow_pickle=False) as old:
                worker.require(set(old.files)==set(decoded) and all(np.array_equal(old[k],v) for k,v in decoded.items()),'Fresh FIT decode exact')
            worker.require(worker.read(point['statistics']['path'],point['statistics']['sha256'])==statistics,'Fresh FIT/drift statistic exact')
            with torch.no_grad():
                singleton=torch.cat([session.predict(x[None,:]) for x in q]).detach().cpu().numpy()
                full=session.predict(q).detach().cpu().numpy()
                reversed_result=session.predict(q.flip(0)).flip(0).detach().cpu().numpy()
            difference=float(np.max(np.abs(singleton-full)));max_group_difference=max(max_group_difference,difference)
            worker.require(np.allclose(singleton,full,rtol=2e-6,atol=1e-5) and np.allclose(full,reversed_result,rtol=2e-6,atol=1e-5),'Query group/permutation invariance within explicit numerical contract')
            worker.require(np.isfinite(singleton).all() and (singleton>0).all(),'Finite physical query prediction')
            if point['step']==0:
                with np.load(ctx['cap']/'PARENT_QUERY_PREDICTION.npz',allow_pickle=False) as old:
                    worker.require(set(old.files)=={'query_ids','prediction'} and np.array_equal(old['query_ids'],np.asarray(query['query_ids'])),'Original stage0 exact parent query identity')
                    exact=np.array_equal(old['prediction'],singleton)
                    if not engineering:worker.require(exact,'Scientific CUDA stage0 must equal actual original GPU terminal predictor')
                    else:worker.require(np.allclose(old['prediction'],singleton,rtol=2e-6,atol=1e-5),'Engineering cross-device parent predictor agreement')
            predpath=out/('step_%06d_query_prediction.npz'%point['step'])
            np.savez(predpath,query_ids=np.asarray(query['query_ids']),prediction=singleton)
            worker.require(e.tree_hash(worker.envelope(ctx,session,state['trace']))==before,'Decode changed reference/model/optimizer/allRNG/runtime')
            checked.append(dict(step=point['step'],checkpoint_sha256=cp['sha256'],complete_state_sha256=cp['complete_state_sha256'],
                FIT_decode_sha256=point['FIT_decode']['sha256'],statistics_sha256=point['statistics']['sha256'],
                query_prediction=dict(path=str(predpath),sha256=worker.sha(predpath),ordered_query_ids_sha256=i['scope_binding']['ordered_query_ids_sha256'])))
        result={k:i[k] for k in ('simulation_only','chain_id','scope','arm','stage','seed','study_binding','scope_binding','parent_binding','initial_state_binding')}
        result.update(schema='warm_adaptation_saved_audit_v1',passed=True,intent_sha256=ctx['intent_sha256'],worker_receipt_sha256=request['worker_receipt']['sha256'],
            stage_completed_steps=i['target_step'],optimizer_updates=0,backward_calls=0,identity=ctx['identity'],saved_points=checked,
            source_and_freeze_exact=True,ordered_IDs_exact=True,all_artifact_hashes_exact=True,freshprocess_disk_saved_decode_checked=True,
            complete_optimizer_all_RNG_checked=True,reference_cache_and_head_moments_checked=True,query_truth_physically_absent=True,
            all_saved_points_checked=True,evaluation_state_unchanged=True)
        if not engineering:ctx['modules']['control_schema'].validate_saved_audit(i,receipt,request['worker_receipt']['sha256'],result)
        worker.write_new(out/'AUDIT.json',result)
        worker.write_new(out/'QUERY_GROUP_DIAGNOSTICS.json',dict(max_abs_singleton_vs_full=max_group_difference,rtol=2e-6,atol=1e-5,
            optimizer_updates=0,query_labels_physically_absent=True,group_checks_do_not_prove_external_generalization=True))
        return result
    except BaseException as error:
        worker.write_new(out/'AUDIT.json.FAILED.json',dict(schema='warm_adaptation_fresh_saved_failure_v1',passed=False,error_type=type(error).__name__,
            error=str(error),checked_points_before_failure=checked,optimizer_updates=0,backward_calls=0,automatic_retry=False))
        raise
    finally:torch.optim.AdamW.step=original_step;torch.Tensor.backward=original_backward

def main():
    p=argparse.ArgumentParser();p.add_argument('--request',required=True);p.add_argument('--request-sha256',required=True)
    p.add_argument('--freeze');p.add_argument('--freeze-sha256');p.add_argument('--engineering',action='store_true');a=p.parse_args()
    worker.require(a.engineering or (a.freeze and a.freeze_sha256),'Scientific saved audit needs new source freeze')
    audit(a.request,a.request_sha256,a.freeze,a.freeze_sha256,engineering=a.engineering)

if __name__=='__main__':main()
