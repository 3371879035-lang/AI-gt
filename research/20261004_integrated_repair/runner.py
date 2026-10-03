"""Steel3 metadata-only supervisor. No implicit training or numerical decoding.

snapshot reports actual evidence and exact process identities. review-graph
consumes an already completed, independent scorer result into queue decisions;
it does not start a second fold, full refit or contest submission.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode=True
ROOT=Path(__file__).resolve().parent
GRAPH=ROOT/'model_dream/graph_diffusion'

def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module);return module
def write(p,value):
    if not p.resolve().is_relative_to(ROOT):raise ValueError('Steel3 output only')
    p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_suffix('.partial')
    t.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');t.replace(p)
def same_identity(expected,actual):
    return all(expected.get(k)==actual.get(k) for k in ('pid','create_time','executable','cmdline'))
def process_status(expected,psutil):
    if not isinstance(expected,dict) or not all(k in expected for k in ('pid','create_time','executable','cmdline')):
        return {'status':'MISSING_IDENTITY_NOT_ASSUMED_RUNNING'}
    try:
        p=psutil.Process(expected['pid'])
        actual=dict(pid=p.pid,create_time=p.create_time(),executable=p.exe(),cmdline=p.cmdline())
        return {'status':'RUNNING_EXACT_IDENTITY' if same_identity(expected,actual) else 'PID_REUSED_OR_IDENTITY_MISMATCH',
                'pid':expected['pid'],'rss_gib':p.memory_info().rss/2**30}
    except psutil.NoSuchProcess:return {'status':'EXITED','pid':expected['pid']}
    except psutil.AccessDenied:return {'status':'IDENTITY_UNVERIFIABLE','pid':expected['pid']}
def evidence(path):
    return {'path':str(path.relative_to(ROOT)),'sha256':sha(path)} if path.exists() else None
def feedback_summary(value):
    keys=('status','result_class','action','recipe_id','report_sha256','scientific_assessed',
          'scientific_negative','dev1_eligible','fullfit_eligible','automatic_dispatch','idempotent')
    return {k:value.get(k) for k in keys}
def graph_snapshot(psutil):
    ready=GRAPH/'READY.json';control=ROOT/'runtime/GRAPH_EXECUTION_CONTROL.json'
    saved=[]
    for p in sorted((GRAPH/'PRIVATE').glob('*/*/PERSISTED.json')):
        r=read(p)
        saved.append({'path':str(p.relative_to(ROOT)),'sha256':sha(p),
                      'actual_fit_calls':r.get('actual_fit_calls',0),
                      'cold_complete':(p.parent/'COLD_COMPLETE.json').exists(),
                      'science_sha256':r.get('science_sha256')})
    count=sum(x['actual_fit_calls'] for x in saved)
    state='SOURCE_ONLY_NO_ACTUAL_FIT' if ready.exists() else 'SOURCE_INCOMPLETE'
    processes=[];receipt=read(control) if control.exists() else None
    if receipt:
        complete=receipt.get('status')=='COMPLETE_FIXED_DEV0_PAIR_SCORER_REPORTED'
        processes.append({'status':'RECORDED_COMPLETE_PROCESS_EXIT','pid':receipt['identity']['pid']}
                         if complete else process_status(receipt.get('identity'),psutil))
        for phase in receipt.get('phases',[]):
            item=({'status':'RECORDED_PHASE_EXIT','pid':phase['child_identity']['pid'],'exit_code':phase['exit_code']}
                  if 'exit_code' in phase else process_status(phase.get('child_identity'),psutil))
            item['phase']=phase['phase'];processes.append(item)
        state=receipt['status']
    elif (ROOT/'reviews/GRAPH_RESOURCE_DEFERRED.json').exists():state='SOURCE_READY_RESOURCE_DEFERRED_ZERO_FITS'
    report=GRAPH/'REPORT.json'
    if report.exists():
        r=read(report)
        state=r['status']
        local={k:r.get(k) for k in ('scope','fold','metrics','delta_vs_parent','treatment_minus_control_min',
                'proposed_dev1_eligible','result_class','actual_fit_calls','fresh_states')}
    else:local=None
    reservations=ROOT/'runtime/OWNED_START_RESERVATIONS/LEDGER.json'
    if reservations.exists():
        for entry in read(reservations).get('entries',[]):
            if entry.get('state')=='LAUNCHED':
                s=process_status(entry.get('identity'),psutil)
                s['reservation_token']=entry.get('token');processes.append(s)
    return {'state':state,'ready':evidence(ready),'execution_receipt':evidence(control),
            'actual_persisted_fit_calls':count,'persisted_states':saved,'processes':processes,
            'local_scorer':local,'report':evidence(report),
            'feedback':feedback_summary(read(ROOT/'runtime/GRAPH_FEEDBACK.json')) if (ROOT/'runtime/GRAPH_FEEDBACK.json').exists() else None,
            'feedback_receipt':evidence(ROOT/'runtime/GRAPH_FEEDBACK.json'),
            'automatic_dev1_or_fullfit':False,'candidate':False}
def snapshot():
    import psutil
    settings=read(ROOT/'SETTINGS.json')
    result={'time_utc':datetime.now(timezone.utc).isoformat(),'root':str(ROOT),
            'resource':{'available_gib':psutil.virtual_memory().available/2**30,
                        'busy_cores':psutil.cpu_percent(interval=.25)*(psutil.cpu_count() or 1)/100,
                        'logical_cores':psutil.cpu_count(),'authorized_total_cap':settings['total_cpu_cap'],
                        'runtime_reserve_gib':settings['runtime_reserve_gib']},
            'graph':graph_snapshot(psutil),
            'reflection':load(ROOT/'reflection_clock.py','steel3_reflection_clock').due(),
            'official_gain':False,'new_verified_zip':None,
            'other_roots_and_processes_modified':False,'metadata_only_no_fit_or_target_decode':True}
    pipeline_file=ROOT/'release_pipeline/pipeline.py'
    if pipeline_file.exists():
        module=load(pipeline_file,'steel3_release_pipeline')
        result['release_pipeline']=module.Pipeline().readiness('INTEGRATED_REPAIR')
    else:result['release_pipeline']={'status':'NOT_IMPLEMENTED','candidate_status':'NOT_READY'}
    if (ROOT/'runtime/QUEUE_DECISIONS.json').exists():
        result['queue']=read(ROOT/'runtime/QUEUE_DECISIONS.json')
    elif result['graph']['report']:
        result['queue']={'state':'ACTUAL_RESULT_EXISTS_METADATA_ADAPTER_CONSUMPTION_PENDING',
                         'root_decision':read(ROOT/'reviews/GRAPH_ROOT_RESULT_REVIEW.json')['actual_decisions'],
                         'automatic_dispatch':False}
    else:result['queue']={'state':'NO_RESULT_YET_NO_FOLLOWUP_DISPATCH'}
    write(ROOT/'runtime/SNAPSHOT.json',result)
    return result
def review_graph():
    path=ROOT/'research_kernel/graph_feedback.py'
    if not path.exists():return {'status':'FEEDBACK_ADAPTER_NOT_READY','actual_fit_dispatched':False}
    result=load(path,'research_kernel.graph_feedback').consume_graph(ROOT)
    adoption=ROOT/'reviews/ASTRA_GRAPH_ROOT_ADOPTION.json'
    if adoption.exists():
        a=read(adoption)
        root_review=ROOT/a['root_result_review'];astra_review=ROOT/a['reflection']
        if sha(root_review)!=a['root_result_review_sha256'] or sha(astra_review)!=a['reflection_sha256']:
            raise ValueError('Root/Astra reviewed evidence drift')
        rr=read(root_review);ar=read(astra_review)
        if rr['science_sha256']!=result.get('science_sha256') or ar['report_sha256']!=result.get('report_sha256'):
            raise ValueError('Reflection does not refer to this actual result')
        q=read(ROOT/'runtime/QUEUE_DECISIONS.json');entry=q['decisions']['graph_diffusion']
        if entry['report_sha256']!=result['report_sha256']:raise ValueError('Queue result identity changed')
        entry.update(root_result_review='COMPLETE',astra_result_review='COMPLETE',
                     root_review_ref=evidence(root_review),astra_review_ref=evidence(astra_review))
        write(ROOT/'runtime/QUEUE_DECISIONS.json',q)
    return feedback_summary(result)
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode',choices=('snapshot','review-graph'))
    args=parser.parse_args()
    value=snapshot() if args.mode=='snapshot' else review_graph()
    print(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False))
if __name__=='__main__':main()
