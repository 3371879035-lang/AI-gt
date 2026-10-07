"""Independently admitted exact-state continuation of the original NAS search.
Original source/config/binding stay immutable. No query features or truth loaded.
Each invocation performs one finite action. No automatic continuation/extraction.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
for _v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):os.environ[_v]='2'
from pathlib import Path
import argparse
import copy
from datetime import datetime,timezone
import hashlib
import json
import subprocess
import sys
import time
import traceback
import psutil

ROOT=Path(__file__).resolve().parent.parent
ADMIT_BEFORE=datetime(2026,10,4,2,0,0,tzinfo=timezone.utc)
STOP_UPDATES=datetime(2026,10,4,3,0,0,tzinfo=timezone.utc)


def require(v,m):
    if not v:raise ValueError(m)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(p,obj):
    with Path(p).open('x',encoding='utf-8') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)
def rooted(p):
    p=Path(p);p=p if p.is_absolute() else ROOT/p;p=p.resolve()
    require(p.is_relative_to(ROOT.resolve()),'Continuation artifacts stay in NAS root');return p
def bound(p):
    p=rooted(p);return {'path':p.relative_to(ROOT).as_posix(),'sha256':sha(p)}
def verified(r):
    require(set(r)=={'path','sha256'},'Exact bound reference');p=rooted(r['path'])
    require(p.is_file() and sha(p)==r['sha256'],'Artifact SHA mismatch: '+str(r['path']));return p

class AdministrativeStop(RuntimeError):pass

def time_guard():
    if datetime.now(timezone.utc)>=STOP_UPDATES:raise AdministrativeStop('UTC03 stop-new-updates')

def validate_contract(path):
    c=read(path)
    require(c.get('schema')=='NAS_search_continuation_contract_v1','Continuation schema')
    require(c.get('arm') in ('L','U'),'Original learned/uniform arm')
    require(type(c.get('from_step')) is int and c['from_step']==500,'Actual first-segment origin500')
    require(type(c.get('to_step')) is int and c['to_step']>500,'New finite completed-step cap')
    points=c['checkpoints']
    require(isinstance(points,list) and points and all(type(v)is int for v in points) and points==sorted(set(points)) and points[0]>500 and points[-1]==c['to_step'],'Only new completed checkpoints')
    require(0<float(c['wall_seconds'])<float('inf'),'Finite wall cap')
    require(c['controller_sha256']==sha(__file__),'Independent immutable continuation controller')
    require(c.get('deadline_utc')==STOP_UPDATES.isoformat(),'Exact update deadline')
    for key in ['parent_freeze','parent_checkpoint','parent_audit','parent_completed','actor_decision']:verified(c[key])
    parent=read(verified(c['parent_freeze']));audit=read(verified(c['parent_audit']));completed=read(verified(c['parent_completed']));decision=read(verified(c['actor_decision']))
    require(parent.get('kind')=='search' and parent['scope']=='repeat_f0_inner','Original search role')
    require(parent['source_sha256']==c['parent_source_sha256'],'Original source map preserved')
    for name,h in parent['source_sha256'].items():require(Path(name).name==name and sha(ROOT/'source'/name)==h,'Original source hash: '+name)
    require(parent['packet_sha256'].keys()=={'FIT.pt'},'Search onlyFIT packet')
    require(sha(ROOT/'packets/FIT.pt')==parent['packet_sha256']['FIT.pt'],'Original FIT bytes')
    ph=c['parent_freeze']['sha256']
    require(completed.get('status')=='COMPLETED' and completed.get('arm')==c['arm'] and completed.get('kind')=='search' and completed.get('science_updates')==500 and completed.get('freeze_sha256')==ph,'Actual original500 completion')
    require(audit.get('pass')is True and audit.get('freeze_sha256')==ph and audit.get('completed_report_sha256')==c['parent_completed']['sha256'],'Independent saved audit binds parent completion')
    require(audit.get('query_truth_present')is False and completed.get('query_truth_present')is False and completed.get('query_features_read')is False,'Parent search had no query')
    rows=[r for r in audit['rows'] if r['step']==500]
    require(len(rows)==1 and rows[0]['checkpoint_sha256']==c['parent_checkpoint']['sha256'] and all(rows[0].get(k)is True for k in ['saved_decode_exact','all_model_optimizer_RNG_restore_exact','all_state_unchanged','metrics_exact']),'Exact audited origin checkpoint')
    originalpoints=[r for r in completed['evaluations'] if r['step']==500]
    require(len(originalpoints)==1 and originalpoints[0]['checkpoint']['sha256']==c['parent_checkpoint']['sha256'],'Parent evaluation origin binding')
    # Actor must explicitly decide this arm and exact segment; never infer from a text proposal.
    choices=decision.get('continuations',[decision])
    matching=[r for r in choices if r.get('arm')==c['arm'] and r.get('from_step')==500 and r.get('to_step')==c['to_step']]
    require(len(matching)==1 and matching[0].get('action') in ('CONTINUE_SEARCH','CONTINUE_EXACT_STATE') and matching[0].get('checkpoints')==points,'Exact actor-selected continuation action')
    dcp=matching[0].get('parent_checkpoint',matching[0].get('origin_checkpoint'))
    require(isinstance(dcp,dict) and dcp.get('sha256')==c['parent_checkpoint']['sha256'],'Actor binds actual parent checkpoint')
    out=rooted(c['output_dir']);require(out.is_relative_to(ROOT/'continuation') and out.name==c['arm'],'New per-arm continuation output only')
    require(out!=ROOT/'continuation'/c['arm'],'Output requires independent segment ID')
    return c,parent,out


def load_fit(parent):
    import torch
    f=torch.load(ROOT/'packets/FIT.pt',map_location='cpu',weights_only=False)
    allowed={'schema','scope','ids','raw22','targets','feature_names','category','fit_units','transforms','target_log_mean','target_log_std','target_names'}
    require({'schema','scope','ids','raw22','targets','feature_names'}<=set(f)<=allowed,'Explicit lawful FIT schema')
    require(f['schema']=='raw22_FIT_v1' and f['scope']=='repeat_f0_inner','FIT scope')
    require(len(f['ids'])==len(set(f['ids']))==1468 and f['raw22'].shape==(1468,22) and f['targets'].shape==(1468,2),'Exact parent population')
    require(bool(torch.isfinite(f['raw22']).all() and torch.isfinite(f['targets']).all() and (f['targets']>0).all()),'Finite positive FIT')
    return f


def make_engine(f,c,parent,device):
    from nas_engine import Engine
    config=copy.deepcopy(parent['config']);config['arm']=c['arm']
    binding={'freeze_sha256':c['parent_freeze']['sha256'],'scope':parent['scope'],'packets':parent['packet_sha256'],'arm':c['arm']}
    return Engine(f,config,binding,device=device,max_updates=c['to_step'])


def metric(y,p,units):
    error=(p.double()-y.double()).abs();w=error.sum(0)/y.double().abs().sum(0)
    return {'wmape_iron':float(w[0]),'wmape_time':float(w[1]),'mae_iron':float(error[:,0].mean()),'mae_time':float(error[:,1].mean()),'local_score':float(100-50*w.sum()),'physical_MAE_training_units':float((error/units.double()).mean())}


def save_point(e,out,origin):
    import torch
    from state_tools import digest
    p=out/f'step{e.step:05d}.pt';require(not p.exists(),'No checkpoint overwrite');torch.save(e.snapshot(),p)
    before=digest(e.computational_state());row={'name':f'{e.arm}_continuation_step{e.step:05d}','arm':e.arm,'step':e.step,'extra_updates':e.step-origin,'checkpoint':bound(p),'counts':dict(e.counts),'computational_state_digest':before}
    for role,packet in [('A',e.A),('B',e.B)]:
        pred=e.predict(packet['raw22']);dest=out/f'{role}{e.step:05d}.pt';require(not dest.exists(),'No prediction overwrite')
        torch.save({'ids':list(packet['ids']),'pred':pred},dest);row[role+'_prediction']=bound(dest)
        row[role]=metric(torch.as_tensor(packet['targets']).cpu(),pred,e.model.fit_units.cpu())
    row['diagnostics']=e.model.diagnostics(e.xA)
    require(digest(e.computational_state())==before,'Saved AB decoding leaves complete state unchanged')
    row['saved_prediction_state_unchanged']=True;return row


def audit_point(e,row):
    import torch
    from state_tools import digest
    e.restore(torch.load(verified(row['checkpoint']),map_location='cpu',weights_only=False),row['step'])
    before=digest(e.computational_state());require(before==row['computational_state_digest'] and e.counts==row['counts'],'Complete restored state')
    for role,packet in [('A',e.A),('B',e.B)]:
        saved=torch.load(verified(row[role+'_prediction']),map_location='cpu',weights_only=False)
        require(set(saved)=={'ids','pred'} and saved['ids']==list(packet['ids']),'Role IDs exact')
        pred=e.predict(packet['raw22']);require(torch.equal(pred,saved['pred']),'Independent saved AB decoder exact')
        require(metric(torch.as_tensor(packet['targets']).cpu(),pred,e.model.fit_units.cpu())==row[role],'Saved AB metrics exact')
    require(e.model.diagnostics(e.xA)==row['diagnostics'] and digest(e.computational_state())==before,'Saved diagnostics and state exact')
    return {'name':row['name'],'step':row['step'],'checkpoint_sha256':row['checkpoint']['sha256'],'A_prediction_sha256':row['A_prediction']['sha256'],'B_prediction_sha256':row['B_prediction']['sha256'],'saved_decode_exact':True,'all_model_optimizer_RNG_restore_exact':True,'all_state_unchanged':True,'metrics_exact':True}


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('mode',choices=['gate','gate_resume','train','audit'])
    ap.add_argument('--contract',required=True);ap.add_argument('--admission');ap.add_argument('--device',choices=['cpu','cuda'],default='cuda');a=ap.parse_args()
    # Own identity first, before source, packet, model or CUDA work. Contract parent
    # is a launch-specific directory, so failed validation still leaves identity.
    contract_path=rooted(a.contract);raw=read(contract_path);out=rooted(raw['output_dir'])
    require(out.is_relative_to(ROOT/'continuation') and out.name in ('L','U'),'Identity directory boundary')
    action_out=out/'engineering'/a.device if a.mode.startswith('gate') else out
    action_out.mkdir(parents=True,exist_ok=True)
    proc=psutil.Process();write(action_out/(a.mode+'_DRIVER.json'),{'pid':proc.pid,'created':proc.create_time(),'exe':proc.exe(),'cmdline':proc.cmdline(),'recorded_utc':datetime.now(timezone.utc).isoformat()})
    started=time.time();e=None
    try:
        time_guard();c,parent,checkedout=validate_contract(contract_path);require(checkedout==out,'Validated output identity')
        sys.path.insert(0,str(ROOT/'source'))
        import torch
        from state_tools import digest
        torch.set_num_threads(2);torch.set_num_interop_threads(2)
        f=load_fit(parent);e=make_engine(f,c,parent,a.device)
        origin=torch.load(verified(c['parent_checkpoint']),map_location='cpu',weights_only=False)
        e.restore(origin,500);parent_state=digest(e.computational_state())
        if a.mode in ('gate','gate_resume'):
            time_guard();event=e.update();result={'state':digest(e.computational_state()),'event':event,'from_step':500,'to_step':501,'parent_state_digest':parent_state}
            if a.mode=='gate_resume':write(action_out/'RESUMED.json',result);return
            cmd=[sys.executable,'-X','utf8','-B',str(Path(__file__).resolve()),'gate_resume','--contract',str(contract_path),'--device',a.device]
            r=subprocess.run(cmd,capture_output=True,text=True,timeout=300)
            (action_out/'resume.stdout.log').write_text(r.stdout,encoding='utf-8');(action_out/'resume.stderr.log').write_text(r.stderr,encoding='utf-8')
            require(r.returncode==0 and read(action_out/'RESUMED.json')==result,'Freshprocess original500 to501 state/event exact')
            write(action_out/'GATE.json',{'pass':True,'contract_sha256':sha(contract_path),'controller_sha256':sha(__file__),'parent_checkpoint_sha256':c['parent_checkpoint']['sha256'],'parent_freeze_sha256':c['parent_freeze']['sha256'],'parent_state_digest':parent_state,'freshprocess_restore_exact':True,'engineering_updates':2,'scientific_updates':0,'query_features_read':False,'query_truth_present':False,'seconds':time.time()-started});return
        if a.mode=='train':
            if datetime.now(timezone.utc)>=ADMIT_BEFORE:raise AdministrativeStop('UTC02 new-phase admission closed')
            require(a.device=='cuda' and a.admission,'Scientific continuation requires CUDA and independent admission')
            admission=read(rooted(a.admission))
            require(admission.get('pass')is True and admission.get('contract_sha256')==sha(contract_path) and admission.get('controller_sha256')==sha(__file__) and admission.get('decision_sha256')==c['actor_decision']['sha256'],'New admission binds contract/controller/actor')
            gatepath=out/'engineering'/a.device/'GATE.json';gate=read(gatepath)
            require(gate.get('pass')is True and gate.get('contract_sha256')==sha(contract_path) and gate.get('controller_sha256')==sha(__file__) and gate.get('parent_checkpoint_sha256')==c['parent_checkpoint']['sha256'],'Completed exact-origin engineering gate')
            require(admission.get('gate_sha256')==sha(gatepath),'Admission binds exact actual gate')
            saved=[];start=time.monotonic();event_path=out/'EVENTS.jsonl'
            with event_path.open('x',encoding='utf-8') as log:
                while e.step<c['to_step']:
                    time_guard()
                    if time.monotonic()-start>=c['wall_seconds']:raise AdministrativeStop('Finite continuation wall cap')
                    ev=e.update();ev['extra_updates']=e.step-500;log.write(json.dumps(ev,allow_nan=False)+'\n');log.flush()
                    time_guard()
                    if e.step in c['checkpoints']:saved.append(save_point(e,out,500))
            torch.cuda.synchronize()
            if time.monotonic()-start>=c['wall_seconds']:raise AdministrativeStop('Finite continuation wall cap after saved point')
            write(out/'COMPLETED.json',{'status':'COMPLETED','kind':'search_continuation','arm':c['arm'],'from_step':500,'to_step':e.step,'science_updates':e.step-500,'total_completed_updates':e.step,'counts':dict(e.counts),'evaluations':saved,'contract_sha256':sha(contract_path),'controller_sha256':sha(__file__),'parent_freeze_sha256':c['parent_freeze']['sha256'],'parent_checkpoint':c['parent_checkpoint'],'parent_state_digest':parent_state,'events_sha256':sha(event_path),'query_features_read':False,'query_truth_present':False,'seconds':time.time()-started,'wall_seconds':c['wall_seconds']})
        else:
            cp=out/'COMPLETED.json';report=read(cp)
            require(report.get('status')=='COMPLETED' and report.get('contract_sha256')==sha(contract_path) and report.get('controller_sha256')==sha(__file__),'Exact continuation completion')
            require(report.get('from_step')==500 and report.get('to_step')==c['to_step'] and report.get('science_updates')==c['to_step']-500 and report.get('parent_state_digest')==parent_state,'Actual extra updates and parent state')
            require([r['step'] for r in report['evaluations']]==c['checkpoints'],'Every new saved point')
            rows=[audit_point(e,row) for row in report['evaluations']]
            ep=out/'EVENTS.jsonl';require(sha(ep)==report['events_sha256'],'Continuation event bytes')
            events=[json.loads(v) for v in ep.read_text(encoding='utf-8').splitlines()]
            require([r['step'] for r in events]==list(range(501,c['to_step']+1)) and [r['extra_updates'] for r in events]==list(range(1,c['to_step']-499)),'No repeated original updates, contiguous extra updates')
            write(out/'AUDIT_COMPLETED.json',{'pass':True,'contract_sha256':sha(contract_path),'controller_sha256':sha(__file__),'parent_freeze_sha256':c['parent_freeze']['sha256'],'completed_report_sha256':sha(cp),'rows':rows,'events_hash_exact':True,'query_features_read':False,'query_truth_present':False,'scientific_retraining_updates':0,'scope':'Independent exact saved AB decoder/fullstate/metric audit; not whole trajectory retraining.','seconds':time.time()-started})
    except AdministrativeStop as ex:
        record={'status':'SUSPENDED_ADMINISTRATIVE','reason':str(ex),'automatic_restart_allowed':False,'scientific_completion':False}
        if e is not None:
            import torch
            p=action_out/(a.mode+'_SUSPENDED.pt');require(not p.exists(),'No suspension overwrite');torch.save(e.snapshot(),p)
            record.update(step=e.step,extra_updates=max(0,e.step-500),snapshot=bound(p))
        write(action_out/(a.mode+'_SUSPENDED.json'),record)
    except Exception as ex:
        write(action_out/(a.mode+'_FAILED.json'),{'error':repr(ex),'traceback':traceback.format_exc()});raise

if __name__=='__main__':main()
