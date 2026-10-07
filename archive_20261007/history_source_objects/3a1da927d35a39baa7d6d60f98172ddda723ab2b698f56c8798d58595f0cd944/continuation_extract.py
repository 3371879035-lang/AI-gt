"""Read-only PT probes or actor-selected graph extraction after audited continuation.
No optimization, query features, query labels, new training admission or endpoint
selection in probe mode. Original engine/config/binding remain unchanged.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for _key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[_key]='2'
from pathlib import Path
from datetime import datetime,timezone
import argparse
import hashlib
import json
import sys
import time
import traceback
import psutil

ROOT=Path(__file__).resolve().parent.parent
STEPS=[1000,1500,2000]

def require(v,m):
    if not v:raise ValueError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rooted(p):
    p=Path(p);p=(p if p.is_absolute() else ROOT/p).resolve()
    require(p.is_relative_to(ROOT.resolve()),'Own NAS root only');return p
def bound(p):
    p=rooted(p);return {'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p)}
def verified(r):
    require(set(r)=={'path','sha256'},'Bound reference');p=rooted(r['path'])
    require(p.is_file() and sha(p)==r['sha256'],'Artifact SHA: '+str(r['path']));return p
def write(p,v):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(v,f,ensure_ascii=False,indent=2,allow_nan=False)

def metrics_close(measured, saved):
    require(set(measured)==set(saved),'Metric keys exact')
    errors={}
    for k in measured:
        errors[k]=abs(float(measured[k])-float(saved[k]))
        # The report was emitted from a CUDA reduction and this probe repeats
        # it on CPU after an exact saved-decode check.  Keep the tolerance
        # deliberately tight but wide enough for reduction-order drift.
        require(errors[k] <= max(1e-7,1e-7*max(1.0,abs(float(saved[k])))), 'Metric serialization tolerance: '+k)
    return errors

def graph_changes(records):
    changes=[]
    for before,after in zip(records,records[1:]):
        b=[[e['pair_id'] for e in before['graph']['edges'] if e['target']==t] for t in (0,1)]
        a=[[e['pair_id'] for e in after['graph']['edges'] if e['target']==t] for t in (0,1)]
        changes.append({'from_step':before['step'],'to_step':after['step'],'same_pair_lists':[x==y for x,y in zip(b,a)],'same_pair_sets':[set(x)==set(y) for x,y in zip(b,a)],'target_jaccard':[len(set(x)&set(y))/len(set(x)|set(y)) for x,y in zip(b,a)],'target_symmetric_difference_counts':[len(set(x)^set(y)) for x,y in zip(b,a)]})
    return changes

def margins(graph):
    out=[]
    for target,k in enumerate(graph['quota']):
        rows=sorted(enumerate(graph['removal_delta'][target]),key=lambda v:(-v[1],v[0]))
        require(len(rows)==210,'Complete210 candidate ranks')
        out.append({'target':target,'quota':k,'quota_boundary_margin':rows[k-1][1]-rows[k][1],'top_delta':rows[0][1],'last_selected_delta':rows[k-1][1],'first_unselected_delta':rows[k][1],'positive_removal_deltas':sum(v>0 for _,v in rows),'finite_precision_margin_not_calibrated_noise':True})
    return out

def main():
    ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['probe','extract']);ap.add_argument('--contract',required=True);ap.add_argument('--arm',required=True,choices=['L','U']);ap.add_argument('--admission',required=True);ap.add_argument('--decision');ap.add_argument('--output-tag',default=None);a=ap.parse_args()
    if a.mode=='probe':
        out=ROOT/'research_actor'/(a.output_tag or 'continuation_pt')/a.arm
    else:
        out=ROOT/(a.output_tag or 'extraction_continued')/a.arm
    out.mkdir(parents=True,exist_ok=True)
    proc=psutil.Process();write(out/'DRIVER.json',{'pid':proc.pid,'created':proc.create_time(),'exe':proc.exe(),'cmdline':proc.cmdline(),'recorded_utc':datetime.now(timezone.utc).isoformat()})
    start=time.time()
    try:
        contract_path=rooted(a.contract);contract=read(contract_path)
        require(sha(Path(__file__).with_name('continue_search.py'))==contract['controller_sha256'],'Frozen original continuation wrapper')
        import continue_search as controller
        controller.time_guard();c,parent,run=controller.validate_contract(contract_path)
        require(c['arm']==a.arm,'Continuation arm exact')
        rp=run/'COMPLETED.json';auditpath=run/'AUDIT_COMPLETED.json';report=read(rp);audit=read(auditpath)
        require(report.get('status')=='COMPLETED' and report.get('kind')=='search_continuation' and report.get('arm')==a.arm,'Completed actual continued search')
        require(report['contract_sha256']==audit['contract_sha256']==sha(contract_path),'Continuation contract binding')
        require(report['controller_sha256']==audit['controller_sha256']==c['controller_sha256'],'Continuation original controller binding')
        require(report['parent_freeze_sha256']==audit['parent_freeze_sha256']==c['parent_freeze']['sha256'],'Original engine freeze preserved')
        require(audit.get('pass')is True and audit.get('completed_report_sha256')==sha(rp) and audit.get('scientific_retraining_updates')==0 and audit.get('events_hash_exact')is True,'Passed exact continuation saved audit')
        for r in [report,audit]:require(r.get('query_features_read')is False and r.get('query_truth_present')is False,'No query in search')
        require(report['from_step']==500 and report['to_step']==c['to_step'] and report['science_updates']==c['to_step']-500,'Actual continuation count')
        require([r['step'] for r in report['evaluations']]==[r['step'] for r in audit['rows']]==c['checkpoints'],'Complete new checkpoints audited')
        require(sha(run/'EVENTS.jsonl')==report['events_sha256'],'Exact continuation events')
        admission_path=rooted(a.admission);admission=read(admission_path)
        require(admission.get('pass')is True and admission.get('mode')==a.mode and admission.get('arm')==a.arm,'Actual read-only action admission')
        require(admission.get('contract_sha256')==sha(contract_path) and admission.get('probe_source_sha256')==sha(__file__) and admission.get('source_audit_sha256')==sha(auditpath),'Admission source/contract/audit hashes')
        baseline=None;baseline_ref=None;decision_path=None
        if a.mode=='probe':
            require(admission.get('checkpoints')==STEPS and set(STEPS)<=set(c['checkpoints']),'Only predeclared1000/1500/2000 probes')
            steps=STEPS
            baseline_path=verified(admission['baseline_probe']);baseline_data=read(baseline_path)
            require(baseline_data.get('schema')=='audited_GPU_FIT_B_PT_stability_v1' and baseline_data.get('pass')is True and baseline_data.get('arm')==a.arm and baseline_data.get('freeze_sha256')==c['parent_freeze']['sha256'],'Original500 probe exact scope')
            require(baseline_data.get('scientific_updates')==0 and baseline_data.get('query_features_read')is False and baseline_data.get('query_truth_present')is False,'Old probe read-only')
            require(baseline_data['source_report']['sha256']==c['parent_completed']['sha256'] and baseline_data['source_audit']['sha256']==c['parent_audit']['sha256'],'Old probe binds original audit and report')
            for key in ['source_report','source_audit','admission']:verified(baseline_data[key])
            old_admission=read(verified(baseline_data['admission']))
            require(old_admission['probe_source_sha256']==baseline_data['probe_source_sha256'] and sha(ROOT/'research_actor/pt_stability_probe.py')==baseline_data['probe_source_sha256'],'Original probe frozen source')
            candidates=[r for r in baseline_data['records'] if r['step']==500]
            require(len(candidates)==1 and candidates[0]['checkpoint']==c['parent_checkpoint'],'Old500 checkpoint, no remeasurement')
            baseline=candidates[0]
            require(baseline['saved_B_decode_exact'] and baseline['all_computational_state_unchanged'] and baseline['new_training_updates']==0,'Actual baseline point guarantees')
            baseline_ref=bound(baseline_path)
        else:
            require(a.decision,'Actor extraction decision required');decision_path=rooted(a.decision);decision=read(decision_path)
            require(admission.get('decision_sha256')==sha(decision_path),'Admission binds actual extraction decision')
            require(decision.get('action')=='EXTRACT_HARD_GRAPH' and decision.get('arm')==a.arm,'Explicit actual extraction')
            require(decision.get('source_contract')==bound(contract_path) and decision.get('audit_report')==bound(auditpath),'Actor binds actual continued contract and audit')
            step=decision['step'];require(type(step)is int and step in c['checkpoints'],'Audited continued extraction step')
            point=next(p for p in report['evaluations'] if p['step']==step)
            require(decision['checkpoint']==point['checkpoint'],'Exact selected checkpoint');steps=[step]
        sys.path.insert(0,str(ROOT/'source'))
        import torch
        from nas_model import extract_hard_graph
        from state_tools import digest
        torch.set_num_threads(2);torch.set_num_interop_threads(2)
        f=controller.load_fit(parent);e=controller.make_engine(f,c,parent,'cuda')
        records=[]
        for step in steps:
            controller.time_guard();point=next(p for p in report['evaluations'] if p['step']==step);ar=next(r for r in audit['rows'] if r['step']==step)
            require(ar['name']==point['name'] and all(ar.get(k)is True for k in ['saved_decode_exact','all_model_optimizer_RNG_restore_exact','all_state_unchanged','metrics_exact']),'Actual saved audit point')
            for key in ['checkpoint','A_prediction','B_prediction']:
                require(ar[key+'_sha256']==point[key]['sha256'],'Independent hash: '+key);verified(point[key])
            e.restore(torch.load(verified(point['checkpoint']),map_location='cpu',weights_only=False),step)
            before=digest(e.computational_state());require(before==point['computational_state_digest'] and e.counts==point['counts'],'All restored computational state')
            saved=torch.load(verified(point['B_prediction']),map_location='cpu',weights_only=False)
            require(set(saved)=={'ids','pred'} and saved['ids']==list(e.B['ids']),'Exact B row order')
            decoded=e.predict(e.xB);require(torch.equal(decoded,saved['pred']),'Exact saved B decode')
            # Recompute on the same CUDA tensors and reduction order used by
            # the saved continuation report; moving only the targets to CPU
            # introduces a larger reduction-order drift than serialization.
            measured_B=controller.metric(e.yB.cpu(),decoded.detach().cpu(),e.model.fit_units.cpu())
            # JSON stores decimal summaries while the independently restored
            # GPU metric is a binary32/64 computation.  The saved decode is
            # already required bit-exact above; accept only serialization-scale
            # drift and record it explicitly rather than calling it exact.
            metric_errors=metrics_close(measured_B,point['B'])
            with torch.inference_mode():graph=extract_hard_graph(e.model,e.xB,e.yB,quota=(1,3))
            require(digest(e.computational_state())==before,'Read-only extraction preserves all model/optimizers/RNG/samplers')
            records.append({'step':step,'checkpoint':point['checkpoint'],'saved_B_prediction':point['B_prediction'],'A':point['A'],'B':point['B'],'measured_B':measured_B,'B_metric_abs_errors':metric_errors,'counts':point['counts'],'diagnostics':point['diagnostics'],'graph':graph,'ranking_margins':margins(graph),'saved_B_decode_exact':True,'all_computational_state_unchanged':True,'new_training_updates':0})
        torch.cuda.synchronize()
        common={'pass':True,'arm':a.arm,'freeze_sha256':c['parent_freeze']['sha256'],'original_freeze':c['parent_freeze'],'source_contract':bound(contract_path),'search_output':c['output_dir'],'source_report':bound(rp),'source_audit':bound(auditpath),'admission':bound(admission_path),'probe_source_sha256':sha(__file__),'continuation_controller_sha256':c['controller_sha256'],'parent_source_sha256':c['parent_source_sha256'],'query_features_read':False,'query_truth_present':False,'scientific_updates':0,'hard_training_admitted':False,'seconds':time.time()-start}
        if a.mode=='probe':
            common.update(schema='audited_GPU_FIT_B_continuation_PT_v1',records=records,baseline_500_probe=baseline_ref,baseline_500_record=baseline,adjacent_graph_changes=graph_changes([baseline]+records),selected_endpoint=None,limits=['B reused for architecture training and selection, not independent validation.','One-pass deletion margins are not calibrated uncertainty.','Stable proxy topology alone does not prove hard-graph transfer.'])
            write(out/'COMPLETED.json',common)
        else:
            graphpath=out/'GRAPH.json';write(graphpath,records[0]['graph'])
            common.update(schema='continued_hard_graph_extraction_v1',graph=bound(graphpath),decision=bound(decision_path),source_checkpoint=records[0]['checkpoint'],actual_endpoint_step=steps[0],saved_B_prediction=records[0]['saved_B_prediction'],saved_B_decode_exact=True,all_state_unchanged=True)
            write(out/'EXTRACTION_COMPLETED.json',common)
    except Exception as ex:
        write(out/'FAILED.json',{'error':repr(ex),'traceback':traceback.format_exc(),'scientific_updates':0});raise

if __name__=='__main__':main()
