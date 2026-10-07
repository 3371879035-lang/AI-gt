"""Read only this new phase's source/snapshot/recorded PIDs and aggregate resources."""
import argparse,datetime,hashlib,importlib.util,json,subprocess,sys,uuid
from pathlib import Path
BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
CONFIG=BASE/'root_warm_admission_v1/scientific_live_admission_v2/RUNTIME_CONFIG.json'
RECOVERY=BASE/'root_warm_admission_v1/scientific_live_admission_v2/DOWNLOAD_RECOVERY_ADMISSION_v2.json'
RECOVERY_SHA='9c49d145451073ae0aa5c7f896dbcb06eed5e5ebf28dc78248ff367a17d94717'
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p,h=None):
    p=Path(p);require(p.is_absolute() and p.is_file() and not p.is_symlink(),'Physical own metadata')
    if h is not None:require(sha(p)==h,'Exact referenced metadata bytes')
    return json.loads(p.read_text('utf-8-sig'))
def identity_status(identity):
    import psutil
    try:
        p=psutil.Process(identity['pid'])
        if p.create_time()!=identity['create_time']:return {'alive':False,'identity_status':'PID_reused'}
        if p.exe()!=identity['executable']:return {'alive':False,'identity_status':'own_executable_mismatch'}
        if p.cmdline()!=identity['argv']:return {'alive':False,'identity_status':'own_argv_mismatch'}
        return {'alive':p.is_running() and p.status()!=psutil.STATUS_ZOMBIE,'identity_status':'own_identity_exact'}
    except psutil.NoSuchProcess:return {'alive':False,'identity_status':'confirmed_absent'}
    except psutil.Error as error:return {'alive':None,'identity_status':'unknown','error':type(error).__name__}
def remote_source(managed):
    return '''import hashlib,json,psutil,subprocess
from pathlib import Path
rows={}
for key,item in '''+repr(managed)+'''.items():
 out=Path(item['output_dir']);identity=item['identity'];row={'kind':item['kind'],'chain_id':item['chain_id'],'recorded_identity':identity}
 try:
  p=psutil.Process(identity['pid'])
  if p.create_time()!=identity['create_time']:row.update(alive=False,identity_status='PID_reused')
  elif p.exe()!=identity['executable']:row.update(alive=False,identity_status='own_executable_mismatch')
  elif p.cmdline()!=identity['argv']:row.update(alive=False,identity_status='own_argv_mismatch')
  else:row.update(alive=p.is_running() and p.status()!=psutil.STATUS_ZOMBIE,identity_status='own_identity_exact')
 except psutil.NoSuchProcess:row.update(alive=False,identity_status='confirmed_absent')
 except psutil.Error as error:row.update(alive=None,identity_status='unknown',error=type(error).__name__)
 row['files']={}
 for name in ['IDENTITY.json','RESULT.json','FAILED.json','AUDIT.json','AUDIT.json.FAILED.json','STATUS.json','UPDATE.json']:
  path=out/name
  if path.is_file():
   raw=path.read_bytes();row['files'][name]={'sha256':hashlib.sha256(raw).hexdigest()}
   if name in ['RESULT.json','FAILED.json','AUDIT.json','AUDIT.json.FAILED.json','STATUS.json','UPDATE.json']:
    v=json.loads(raw);row['files'][name]['summary']={k:v[k] for k in ['status','stage_completed_steps','segment_updates','optimizer_steps','backward_calls','passed','optimizer_updates','error_type','error','completed_updates_before_failure'] if k in v}
 row['saved_steps_unreviewed']=[int(x.name.split('_')[1]) for x in out.glob('step_*_FIT_statistics.json')]
 rows[key]=row
gpu=subprocess.run(['nvidia-smi','-i','0','--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=10)
resources={'CPU_aggregate_percent':psutil.cpu_percent(interval=.5),'RAM_available_bytes':psutil.virtual_memory().available,'RAM_total_bytes':psutil.virtual_memory().total,'GPU_returncode':gpu.returncode,'GPU_aggregate_csv':gpu.stdout.strip()}
print(json.dumps({'own_recorded_children':rows,'aggregate_resources':resources,'process_enumeration':False,'updates_or_restart_or_audit_calls':0}))
'''
def observe(config_path,config_sha,remote=False):
    config=read(config_path,config_sha);contract=read(config['contract']['path'],config['contract']['sha256'])
    for n,h in {**config['source_hashes'],**config['native_source_hashes']}.items():require(sha(BASE/'controller_v1'/n)==h,'Current own source changed '+n)
    run=Path(config['run_directory']);recovery_ref=None
    if RECOVERY.is_file():
        authority=read(RECOVERY,RECOVERY_SHA);fork=Path(authority['new_ledger_directory'])
        require(authority['schema']=='root_warm_download_recovery_admission_v1' and authority['status']=='ADMITTED' and authority['scope']=='transport_and_ledger_only','Only exact admitted transport recovery')
        require(authority['config']=={'path':str(config_path),'sha256':config_sha},'Recovery uses original unchanged config')
        require(authority['original_native_source_hashes']==config['native_source_hashes'],'Recovery uses same frozen native sources')
        require(sha(BASE/'controller_v1/recover_download_attention_v2.py')==authority['recovery_source_sha256'],'Recovery wrapper source exact')
        for key in ('last_valid_snapshot','fault_snapshot'):
            read(authority[key]['path'],authority[key]['sha256'])
        require(fork.resolve().parent==(BASE/'controller_v1').resolve() and fork.name.startswith('runtime_warm_recovery_'),'Only own admitted fork')
        if (fork/'LATEST.json').is_file():
            run=fork;recovery_ref={'path':str(RECOVERY),'sha256':RECOVERY_SHA,'parent_snapshot':authority['last_valid_snapshot'],'preserved_fault_snapshot':authority['fault_snapshot']}
    require(run.resolve().is_relative_to((BASE/'controller_v1').resolve()),'Only own new runtime')
    latest=read(run/'LATEST.json');snapshot=read(latest['path'],latest['sha256']);state=snapshot['state']
    require(snapshot['schema']=='warm_native_runtime_snapshot_v1' and digest(state)==snapshot['state_sha256'] and state['config_sha256']==config_sha,'Immutable live snapshot integrity')
    core=state['controller']['state'];require(core['study_binding']==contract['study_binding'],'Same source/freeze active authority')
    chains=core['chains'];managed=state['managed'];identity=state.get('controller_own_identity')
    report={'schema':'warm_phase_read_only_observation_v1','at_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'config':{'path':str(config_path),'sha256':config_sha},'runtime':str(run),'immutable_snapshot':latest,'recovery_authority':recovery_ref,
        'serial':state['serial'],'closed':state['closed'],'attention':state['attention'],'study_binding':contract['study_binding'],
        'controller_identity':identity,'controller_identity_status':identity_status(identity) if identity else None,
        'managed_worker_count':sum(v['kind']=='worker' for v in managed.values()),'managed_audit_count':sum(v['kind']=='audit' for v in managed.values()),
        'chain_statuses':{k:c['status'] for k,c in chains.items()},'audited_scientific_updates':sum(6000 for c in chains.values() if c['status']=='audited'),
        'worker_result_validated_scientific_updates':sum(6000 for c in chains.values() if c['status'] in ('result_received','audited')),
        'completed_audited_savepoints':sum(4 for c in chains.values() if c['status']=='audited'),
        'prospective_admitted_new_updates':72000,'ongoing_updates_unknown':bool(managed),'ongoing_updates_not_inferred_from_utilization':True,
        'native_launch_or_audit_or_training_or_truth_calls':0,'source_or_metadata_mutations':False}
    if remote:
        transport=config['transport'];tr=transport['task_remote'];require(sha(tr['path'])==tr['sha256'],'Pinned own task transport')
        spec=importlib.util.spec_from_file_location('warm_read_only_transport',tr['path']);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        result=subprocess.run(['ssh',*module.SSH_OPTIONS,module.HOST,transport['remote_python'],'-X','utf8','-B','-'],
            input=remote_source(managed).encode(),capture_output=True,timeout=60,shell=False)
        require(result.returncode==0,'Own read-only SSH failed: '+result.stderr.decode('utf-8','replace')[-1000:])
        report['actual_remote_observation']=json.loads(result.stdout.decode('utf8'))
    return report
def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default=str(CONFIG));p.add_argument('--config-sha256',default='b4687c02f2fa3bba873abe5c4dd84707cfe0e52edaa497a1b1c57d845847e2cf')
    p.add_argument('--remote',action='store_true');p.add_argument('--output');a=p.parse_args()
    require(sys.flags.utf8_mode and sys.flags.dont_write_bytecode,'Dpython utf8 -B');r=observe(Path(a.config),a.config_sha256,a.remote)
    if a.output:
        out=Path(a.output);require(out.is_absolute() and out.resolve().is_relative_to(BASE.resolve()) and not out.exists(),'Only new own observation output')
        out.write_text(json.dumps(r,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');print(json.dumps({'path':str(out),'sha256':sha(out),'serial':r['serial'],'remote_observation':r.get('actual_remote_observation')},ensure_ascii=False))
    else:print(json.dumps(r,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
