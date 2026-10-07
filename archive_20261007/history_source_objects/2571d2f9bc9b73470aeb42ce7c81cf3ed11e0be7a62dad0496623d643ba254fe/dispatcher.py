"""History-checked policy decisions retain their order through one global queue."""
from __future__ import annotations
import copy
import importlib.util
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
v1=load('_dispatch_v1_guards',HERE.parent/'agent_dream_20260927/dispatcher.py')
policy=load('_policy_v2',HERE/'policy.py')

def plan_dispatch(repo_root,request_path,*,ranker=None):
    receipt,inputs,_=v1._plan(repo_root,request_path,ranker=ranker or policy.rank_proposals)
    request=inputs.json(request_path)
    by_proposal={p['id']:p for p in request['proposals']}
    mappings={(r['batch_path'],r['frozen_job_id']):r for r in receipt['job_provenance']}
    scheduled={j['id']:j for j in receipt['scheduler_jobs']}
    ordered=[];seen=set()
    for ident in receipt['selected_proposal_ids']:
        p=by_proposal[ident]
        key=inputs.path(p['batch_path']).relative_to(inputs.root).as_posix()
        b=inputs.json(key);jobs={j['id']:j for j in b['jobs']}
        refs=[j['id'] for j in b['jobs'] if j.get('kind')=='reference']
        for j in policy.ordered_job_closure(jobs,p['candidate_job_ids'],refs):
            if (key,j) not in seen:
                ordered.append(mappings[key,j]);seen.add((key,j))
    if seen!=set(mappings): raise ValueError('Ordered closure differs from validated dependency set')
    receipt['job_provenance']=ordered
    receipt['scheduler_jobs']=[scheduled[r['scheduler_job_id']] for r in ordered]
    receipt['scheduler_run_dir']=str(inputs.path(f"work/agent_dream_20260927_v2/runs/{request['round_id']}/scheduler",exists=False))
    # Bind implementation as well as data. Fixtures use a separate empty repo.
    for path in (Path(v1.__file__),HERE/'policy.py',Path(__file__)):
        if path.is_relative_to(inputs.root): inputs.read(path)
    inputs.unchanged()
    receipt['input_sha256']=dict(sorted(inputs.hashes.items()))
    receipt['limitations']=['Agent-authored proposals ranked by v2 policy; not an independently inventing predictor.',
                           'Replay measures realized known bundles only; unknown counterfactuals are not scores.',
                           'Each context ranked separately; resource queue may combine independent contexts.']
    receipt.pop('plan_sha256',None);receipt['plan_sha256']=v1.fingerprint(receipt)
    return receipt

def execute_group(repo_root,request_paths,diagnostic_batches,output,*,execute=False,executor=None):
    inputs=v1.Inputs(repo_root)
    plans=[plan_dispatch(repo_root,p) for p in request_paths]
    jobs=[];seen={}
    for plan in plans:
        inputs.verify_hashes(plan['input_sha256'])
        for row in plan['job_provenance']:
            target=inputs.path(row['batch_path']).parent/'jobs'/row['frozen_job_id']
            v1.require(not target.exists(),'Refuse to relaunch existing model output')
        for j in plan['scheduler_jobs']:
            if j['id'] in seen:
                v1.require(seen[j['id']]==j,'Conflicting shared reference job')
            else:
                seen[j['id']]=j;jobs.append(j)
    diagnostics=[]
    for bpath in diagnostic_batches:
        bpath=inputs.path(bpath);b=inputs.json(bpath)
        p=inputs.json(bpath.parent/'PROTOCOL.json',b['protocol_sha256'])
        inputs.verify_hashes(p['source_and_input_sha256'])
        v1.require(p['all_components_refit'] is True and p['competition_data_read'] is False and p['official_score'] is None,'Bad diagnostic scope')
        for j in b['scheduler_jobs']:
            cmd=j['command'];q=inputs.json(cmd[3])
            v1.require(len(cmd)==4 and cmd[2]=='worker' and Path(cmd[0]).resolve()==Path(sys.executable).resolve(),'Bad diagnostic command')
            worker=inputs.path(cmd[1]);v1.require(worker.relative_to(inputs.root).as_posix() in p['source_and_input_sha256'],'Unfrozen worker')
            v1.require(inputs.path(cmd[3])==bpath.parent/'queue'/(j['id']+'.json') and inputs.path(j['cwd'])==inputs.root,
                       'Diagnostic queue/cwd differs from its batch')
            v1.require(worker.parent==bpath.parent.parents[1],'Diagnostic worker belongs to another stage')
            v1.require(q['id']==j['id'] and q['protocol_sha256']==b['protocol_sha256'],'Diagnostic identity mismatch')
            v1.require(not (bpath.parent/'jobs'/j['id']).exists(),'Diagnostic already started')
            v1.require(j['id'] not in seen,'Duplicate diagnostic');seen[j['id']]=j;jobs.append(j)
        diagnostics.append(dict(batch=bpath.relative_to(inputs.root).as_posix(),protocol_sha256=b['protocol_sha256']))
    resources=dict(reserve_gib=2.5,reserve_threads=2,target_cpu_percent=85.,ramp_interval=4.,warmup_seconds=8.,timeout_seconds=3600.)
    scheduler=inputs.path('work/structural_dream_20260927/resource_scheduler.py');inputs.read(scheduler)
    output=inputs.path(output,exists=False);v1.require(not output.exists(),'Group output exists')
    inputs.unchanged()
    receipt=dict(status='planned',plans=plans,diagnostics=diagnostics,scheduler_jobs=jobs,
                 resource_policy=resources,worker_limit=None,input_sha256=inputs.hashes,
                 distinction='Scale diagnostic is preregistered, not selected using another context score.')
    if not execute:return receipt
    output.mkdir(parents=True)
    (output/'PLAN.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    fn=executor or v1.load_function(scheduler,'execute_jobs')
    receipt['execution']=fn(copy.deepcopy(jobs),output/'scheduler',**resources)
    inputs.unchanged()
    expected={j['id'] for j in jobs};actual={r['id'] for r in receipt['execution']['results']}
    v1.require(expected==actual,'Executor result IDs differ')
    receipt['status']=receipt['execution']['status']
    (output/'EXECUTION.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return receipt
