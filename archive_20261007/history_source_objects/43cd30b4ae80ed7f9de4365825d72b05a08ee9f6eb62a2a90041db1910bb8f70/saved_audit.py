"""Fresh-process disk decoder of EVERY point saved by one completed segment.

No optimizer/backward call is permitted, including during reconstruction.
Terminal-only checking cannot satisfy this audit schema.
"""
import argparse
from pathlib import Path
import sys
import research_worker as worker

def audit(request_path,request_sha,freeze_path,freeze_sha,device):
    request=worker.read(request_path,request_sha)
    worker.require(set(request)=={'schema','intent','worker_receipt','output'} and request['schema']=='feature_stage_saved_audit_request_v1','Closed freshsaved request')
    for key in ('intent','worker_receipt'):worker.require(set(request[key])=={'path','sha256'},'Closed audit input reference')
    ctx=worker.validate_context(request['intent']['path'],request['intent']['sha256'],freeze_path,freeze_sha,device,entry='saved_audit.py')
    ctx=worker.packets(worker.runtime(ctx));torch=ctx['torch'];np=ctx['np'];e=ctx['modules']['stage_engine'];i=ctx['intent']
    receipt=worker.read(request['worker_receipt']['path'],request['worker_receipt']['sha256'])
    if not ctx['synthetic']:ctx['modules']['control_schema'].validate_worker_receipt(i,receipt)
    worker.require(receipt['intent_sha256']==ctx['intent_sha256'] and receipt['study_binding']==i['study_binding'] and receipt['scope_binding']==i['scope_binding'],'Actual worker receipt identity')
    worker.require(receipt['status']=='completed' and receipt['stage_completed_steps']==i['target_step']
        and receipt['segment_updates']==receipt['optimizer_steps']==receipt['backward_calls']==i['target_step']-i['start_step'],'Actual positive segment ledger')
    records=receipt['checkpoint_records'];expected=ctx['freeze'].get('engineering_checkpoint_points',[0,1,2,3]) if ctx['synthetic'] else ([0,6000] if i['stage']=='ssl' else [0,500,2000,6000,12000,20000])
    points=sorted({i['start_step'],i['target_step']}|{p for p in expected if i['start_step']<p<=i['target_step']})
    worker.require([r['step'] for r in records]==points and records[-1]['checkpoint']==receipt['terminal_checkpoint'],'ALL segment savepoints required')
    output=Path(request['output']);worker.require(output.is_absolute() and not output.exists() and not output.resolve().is_relative_to(ctx['capsule'].resolve()),'New audit output outside capsule')
    original_step=torch.optim.AdamW.step;original_backward=torch.Tensor.backward
    def forbidden(*args,**kwargs):raise RuntimeError('Freshsaved audit may not optimize/backpropagate')
    torch.optim.AdamW.step=forbidden;torch.Tensor.backward=forbidden
    checked=[]
    try:
        for record in records:
            state=worker.checkpoint_value(ctx,{k:record['checkpoint'][k] for k in ('path','sha256')})
            worker.require(state['intent']==i and state['session']['step']==record['step'] and e.tree_hash(state)==record['checkpoint']['complete_state_sha256'],'Actual point complete state/intent digest')
            session=worker.construct(ctx,state)
            worker.require(e.tree_hash(worker.envelope(ctx,session,state['trace'],state['ledger']))==record['checkpoint']['complete_state_sha256'],'Disk optimizer/allRNG/stats/modes/grads restore byteexact')
            decoded,statistics=worker.decode(ctx,session)
            worker.require(worker.sha(record['FIT_decode']['path'])==record['FIT_decode']['sha256'],'FIT decode physical bytes')
            with np.load(record['FIT_decode']['path'],allow_pickle=False) as saved:
                expected_values={k:v for k,v in decoded.items() if not k.startswith('query')}
                worker.require(set(saved.files)==set(expected_values) and all(np.array_equal(saved[k],v) for k,v in expected_values.items()),'FIT encoder/physical decode exact')
            saved_stats=worker.read(record['statistics']['path'],record['statistics']['sha256'])
            worker.require(saved_stats==statistics,'FIT-only scalar evaluation exact')
            if i['stage']=='head':
                prediction=record['prediction'];worker.require(worker.sha(prediction['path'])==prediction['sha256'],'Query prediction bytes')
                with np.load(prediction['path'],allow_pickle=False) as saved:
                    worker.require(set(saved.files)=={'query_ids','prediction'} and np.array_equal(saved['query_ids'],decoded['query_ids'])
                        and np.array_equal(saved['prediction'],decoded['query_prediction']),'Queryfeatures-only saved decode exact')
            else:worker.require(record['prediction'] is None,'SSL cannot contain a query prediction')
            worker.require(e.tree_hash(worker.envelope(ctx,session,state['trace'],state['ledger']))==record['checkpoint']['complete_state_sha256'],'Every decode preserves complete state')
            checked.append({'step':record['step'],'checkpoint_sha256':record['checkpoint']['sha256'],
                'complete_state_sha256':record['checkpoint']['complete_state_sha256'],'FIT_decode_byteexact':True,
                'query_decode_byteexact':i['stage']=='head','complete_training_state_unchanged':True})
        terminal=records[-1]['checkpoint']
        result={'schema':'feature_stage_saved_audit_v1','simulation_only':i['simulation_only'],'worker_receipt_sha256':request['worker_receipt']['sha256'],
            'intent_sha256':ctx['intent_sha256'],'study_binding':i['study_binding'],'scope_binding':i['scope_binding'],
            'stage':i['stage'],'stage_completed_steps':i['target_step'],'terminal_checkpoint_sha256':terminal['sha256'],
            'complete_state_sha256':terminal['complete_state_sha256'],'passed':True,'optimizer_updates':0,'backward_calls':0,
            'source_and_freeze_exact':True,'ordered_IDs_exact':True,'all_artifact_hashes_exact':True,
            'freshprocess_disk_saved_decode_checked':True,'complete_optimizer_RNG_stats_checked':True,
            'query_truth_physically_absent':True,'frozen_SSL_boundary_exact':True,'all_saved_points_checked':checked,
            'checked_saved_point_count':len(checked),'identity':worker.own_identity(),'synthetic_engineering_only':ctx['synthetic']}
        if i['stage']=='head':result['prediction_sha256']=receipt['prediction']['sha256']
        if not ctx['synthetic']:ctx['modules']['control_schema'].validate_saved_audit(i,receipt,request['worker_receipt']['sha256'],result)
        worker.write_new(output,result);return result
    except BaseException as error:
        worker.write_new(output.with_name(output.name+'.FAILED.json'),{'schema':'feature_stage_saved_audit_failure_v1','passed':False,
            'error_type':type(error).__name__,'error':str(error),'optimizer_updates':0,'backward_calls':0,
            'checked_points_before_failure':checked,'automatic_retry':False})
        raise
    finally:torch.optim.AdamW.step=original_step;torch.Tensor.backward=original_backward

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--request',required=True);parser.add_argument('--request-sha',required=True)
    parser.add_argument('--freeze',required=True);parser.add_argument('--freeze-sha',required=True);parser.add_argument('--device',choices=['cpu','cuda:0'],required=True)
    args=parser.parse_args();audit(args.request,args.request_sha,args.freeze,args.freeze_sha,args.device)

if __name__=='__main__':main()
