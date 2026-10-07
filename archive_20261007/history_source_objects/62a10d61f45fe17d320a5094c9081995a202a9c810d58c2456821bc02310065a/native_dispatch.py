"""Hash-bound literal argv launch. No SSH, no default approval or retry.

Production job source/admission validation is delegated to the already bound
candidate_contract before Popen. Identity is saved before interpreting results.
The same argv is suitable for the task's established remote native adapter.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time
from loop_protocol import require,read,verify,sha,publish,ref

def prepare(job_ref,admission_ref,source_directory,python_executable,outdir,fixture=False):
    j=read(job_ref);a=read(admission_ref);src=Path(source_directory).resolve()
    require(j['schema']=='coefficient_candidate_job_v2','Candidate API v2')
    require(a.get('schema')=='coefficient_root_admission_v1' and a.get('passed') is True and a.get('approved_by')=='root','Actual Root certificate')
    require(a.get('request_sha256')==job_ref['sha256'] and a.get('request_path')==job_ref['path'],'External whole-job certificate')
    for k in ('scope_id','scope_kind','from_step','to_step'):require(a.get(k)==j[k],'Exact admission '+k)
    require(j['arm'] in a.get('arms',[]) and a.get('source_hashes')==j['source_hashes'] and a.get('proposal_sha256')==j['proposal']['sha256'],'Exact source/arm/proposal admission')
    require(Path(python_executable).is_absolute() and Path(python_executable).is_file(),'Actual Python path')
    require(not Path(outdir).exists(),'Worker owns new output directory')
    if fixture:
        require(a.get('simulation_only') is True and j['mode']=='engineering_cpu_FIT_zero' and j['from_step']==j['to_step']==0,'Zero-update fixture only')
        require(j['source_hashes']=={'candidate_worker.py':sha(src/'candidate_worker.py')},'Fixture source hash')
    else:
        core=src/'candidate_contract.py';require(sha(core)==j['source_hashes']['candidate_contract.py'],'Bound pure admission validator')
        for name,h in j['source_hashes'].items():require(sha(src/name)==h,'Every actual source file')
        spec=importlib.util.spec_from_file_location('bound_candidate_contract',core)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        module.validate_binding(j,src,admission_ref=admission_ref,request_ref=job_ref)
    return [str(python_executable),'-X','utf8','-B',str(src/'candidate_worker.py'),
        '--request',job_ref['path'],'--request-sha256',job_ref['sha256'],
        '--admission',admission_ref['path'],'--admission-sha256',admission_ref['sha256'],
        '--outdir',str(Path(outdir).resolve())]

def dispatch(job_ref,admission_ref,source_directory,python_executable,outdir,ledger_directory,fixture=False):
    argv=prepare(job_ref,admission_ref,source_directory,python_executable,outdir,fixture)
    ledger=Path(ledger_directory);ledger.mkdir(parents=True,exist_ok=True)
    # Claim is exclusive, stays present on unknown launch outcome. Never auto-retry.
    claim=ledger/('DISPATCH_INTENT_'+job_ref['sha256']+'.json')
    publish(claim,dict(schema='model_native_dispatch_intent_v2',job_ref=job_ref,admission_ref=admission_ref,
        argv=argv,simulation_only=fixture,automatic_retry_allowed=False))
    stdout=(ledger/('STDOUT_'+job_ref['sha256']+'.log')).open('xb')
    stderr=(ledger/('STDERR_'+job_ref['sha256']+'.log')).open('xb')
    child=subprocess.Popen(argv,stdout=stdout,stderr=stderr,shell=False)
    publish(ledger/('CHILD_RAW_'+job_ref['sha256']+'.json'),dict(pid=child.pid,
        expected_argv=argv,job_ref=job_ref,admission_ref=admission_ref,
        identity_status='handshake_pending',simulation_only=fixture))
    try:
        import psutil
        p=psutil.Process(child.pid);identity=dict(pid=child.pid,create_time=p.create_time(),
            exe=p.exe(),cmdline=p.cmdline())
        # Windows cmdline quotes are normalized by psutil; exact list is required.
        require(identity['cmdline']==argv,'Exact own child argv handshake')
        require(os.path.normcase(str(Path(identity['exe']).resolve()))==os.path.normcase(str(Path(python_executable).resolve())),'Own executable identity')
        identity_ref=publish(ledger/('CHILD_CREATED_'+job_ref['sha256']+'.json'),dict(
            schema='model_native_child_identity_v2',identity=identity,expected_argv=argv,
            job_ref=job_ref,admission_ref=admission_ref,dispatch_intent=ref(claim),simulation_only=fixture))
    except Exception:
        # Do not kill or repeat an identity-unknown child. Preserve intent for Root.
        stdout.close();stderr.close();raise
    stdout.close();stderr.close()
    return child,identity_ref

def inspect_identity(identity_ref):
    import psutil
    record=read(identity_ref);i=record['identity']
    try:
        p=psutil.Process(i['pid'])
        exact=p.create_time()==i['create_time'] and p.exe()==i['exe'] and p.cmdline()==i['cmdline']
        return 'alive_exact' if exact else 'identity_mismatch_unknown'
    except psutil.NoSuchProcess:return 'confirmed_absent'
    except psutil.Error:return 'identity_unknown'

def main():
    p=argparse.ArgumentParser();p.add_argument('--job',required=True);p.add_argument('--job-sha256',required=True)
    p.add_argument('--admission',required=True);p.add_argument('--admission-sha256',required=True)
    p.add_argument('--source-directory',required=True);p.add_argument('--python',required=True)
    p.add_argument('--outdir',required=True);p.add_argument('--ledger-directory',required=True)
    p.add_argument('--execute',action='store_true');args=p.parse_args()
    j={'path':args.job,'sha256':args.job_sha256};a={'path':args.admission,'sha256':args.admission_sha256}
    if args.execute:
        _,i=dispatch(j,a,args.source_directory,args.python,args.outdir,args.ledger_directory)
        print(json.dumps(i))
    else:print(json.dumps(prepare(j,a,args.source_directory,args.python,args.outdir)))
if __name__=='__main__':main()
