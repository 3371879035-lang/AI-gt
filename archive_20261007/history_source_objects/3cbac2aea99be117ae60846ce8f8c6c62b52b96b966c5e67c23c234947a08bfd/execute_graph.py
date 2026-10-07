"""Root-authorized finite graph execution. No retry or implicit new mechanism."""
import hashlib
import json
from pathlib import Path
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
import psutil

ROOT=Path(__file__).resolve().parents[1]
H=ROOT/'model_dream/graph_diffusion'
RECEIPT=ROOT/'runtime/GRAPH_EXECUTION_CONTROL.json'

def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def utc(): return datetime.now(timezone.utc).isoformat()
def write(p,v):
    if not p.resolve().is_relative_to(ROOT): raise ValueError('Steel3 output only')
    p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.partial');temp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');temp.replace(p)
def identity(pid):
    p=psutil.Process(pid)
    return dict(pid=p.pid,create_time=p.create_time(),executable=p.exe(),cmdline=p.cmdline())

def main():
    if RECEIPT.exists() or (H/'PAIR_START.json').exists() or (H/'PREPARE_START.json').exists():
        raise RuntimeError('Prior execution evidence exists; no duplicate or automatic retry')
    ready=read(H/'READY.json')
    for rel,digest in ready['source_hashes'].items():
        if sha(H/rel)!=digest: raise ValueError('Frozen caller/science drift '+rel)
    for group in ('external_source_hashes','input_hashes'):
        for path,digest in ready[group].items():
            if sha(Path(path))!=digest: raise ValueError('Dependency/input drift '+path)
    if ready['science_sha256']!='3b8165b694247bfa9ec02f8738817e975b54cd0659f4aa8a6dc815da31ea4814':
        raise ValueError('Approved fixed science identity')
    profile=read(ROOT/'SETTINGS.json')
    free=psutil.virtual_memory().available/2**30
    busy=psutil.cpu_percent(interval=.5)*psutil.cpu_count()/100
    minimum=max(profile['preimport_min_gib'],profile['runtime_reserve_gib']+profile['default_unknown_worker_gib'])
    if free<minimum or busy+1>profile['total_cpu_cap']:
        report=dict(status='RESOURCE_DEFERRED_ZERO_FITS_BEFORE_START',available_gib=free,busy_cores=busy,
                    required_available_gib=minimum,actual_fit_calls=0,time_utc=utc())
        write(ROOT/'reviews/GRAPH_RESOURCE_DEFERRED.json',report);print(json.dumps(report));return
    approval=dict(status='ROOT_APPROVED_FIXED_DEV0_GRAPH_PAIR',ready_sha256=sha(H/'READY.json'),
                  source_accepted=True,query_truth_absent_from_fit_worker=True,
                  fit_calls=4,sparse_solves=2,fresh_states=4,parent_recipe_hash=ready['parent_recipe_hash'],
                  root_read=['science.py','common.py','packet_prepare.py','fit_worker.py','cold_worker.py','run.py','scorer.py'],
                  science_peer_review=ready['source_hashes']['PROVENANCE/GRAPH_DIFFUSION_INDEPENDENT_SOURCE_REVIEW.json'],
                  stage_scope='FIT capsules only; separate B scorer, outer VA never decoded',
                  actual_gain_unknown=True,time_utc=utc())
    if (H/'ROOT_GATE.json').exists():
        old=read(H/'ROOT_GATE.json')
        if old['ready_sha256']!=approval['ready_sha256']: raise ValueError('Existing gate refers to a different source')
    else:
        with (H/'ROOT_GATE.json').open('x',encoding='utf-8') as f: json.dump(approval,f,ensure_ascii=False,indent=2)
    write(ROOT/'reviews/GRAPH_ROOT_EXECUTION_REVIEW.json',approval)
    receipt=dict(status='EXECUTING_FINITE_PAIR_NOT_COMPLETE',identity=identity(os.getpid()),start_utc=utc(),
                 ready_sha256=sha(H/'READY.json'),resource_admission={'available_gib':free,'busy_cores':busy},phases=[])
    write(RECEIPT,receipt)
    phases=[('preflight','run.py',['--preflight']),('prepare','packet_prepare.py',[]),
            ('fit_and_cold','run.py',['--pair']),('scorer','scorer.py',[])]
    for name,script,args in phases:
        cmd=[sys.executable,'-X','utf8','-B',str(H/script),*args]
        log=ROOT/'runtime'/('GRAPH_'+name+'.log')
        with log.open('x',encoding='utf-8') as out:
            child=subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,cwd=H,
                                   creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            phase=dict(phase=name,start_utc=utc(),child_identity=identity(child.pid),log=str(log.relative_to(ROOT)))
            receipt['phases'].append(phase);write(RECEIPT,receipt)
            code=child.wait();phase.update(exit_code=code,end_utc=utc());write(RECEIPT,receipt)
        if code:
            receipt.update(status='EXECUTION_INCOMPLETE_ERROR_PRESERVED_NO_FIT_RETRY',failed_phase=name,end_utc=utc())
            write(RECEIPT,receipt);print(json.dumps(receipt,ensure_ascii=False));sys.exit(code)
    report=read(H/'REPORT.json')
    if report['actual_fit_calls']!=4 or report['fresh_states']!=4: raise ValueError('Actual pair count contract')
    receipt.update(status='COMPLETE_FIXED_DEV0_PAIR_SCORER_REPORTED',end_utc=utc(),
                   report_sha256=sha(H/'REPORT.json'),actual_fit_calls=4,fresh_states=4,
                   automatic_dev1_or_fullfit=False,new_candidate=False)
    write(RECEIPT,receipt)
    print(json.dumps({'status':receipt['status'],'metrics':report['metrics'],
                      'delta_vs_parent':report['delta_vs_parent'],
                      'treatment_minus_control_min':report['treatment_minus_control_min'],
                      'proposed_dev1_eligible':report['proposed_dev1_eligible']},ensure_ascii=False))

if __name__=='__main__': main()
