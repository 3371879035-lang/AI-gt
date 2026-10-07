"""Root-only new CUDA engineering freeze/admission and identity-first launch."""
from pathlib import Path, PurePosixPath
import argparse, hashlib, importlib.util, json, shlex, zipfile

BASE=Path(__file__).resolve().parent.parent
GPU=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003')
ROOT=PurePosixPath('/home/ubuntu/ai_gt_gpu_20261003/warm_adaptation_engineering_root_v1')
CORE='ef07ad263b0fbaaf474c10d0fb5f0b6e14140e7c21e3d799a0f5ceed116afda4'
PROP='3927c8b94ad26a80c06514f209b9a5c107e7e4755a1ecb19ade636edc71e5699'
RUNNER='4ed76502f50abf812c18a3324c30cd0b97cbedeab13c6e41a1f452e273721259'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(ok,msg):
    if not ok:raise ValueError(msg)
def read(p,h):
    require(Path(p).is_file() and sha(p)==h,'Verified evidence '+str(p));return json.loads(Path(p).read_text('utf-8-sig'))
def digest(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def put(p,v):
    require(not p.exists(),'No metadata overwrite');p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');return sha(p)
def remote_ref(rel,h):return {'path':str(ROOT/'source_release_v2'/rel),'sha256':h}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--launch',action='store_true');a=parser.parse_args()
    local=BASE/'root_warm_admission_v1'/'CUDA_source_release_v2';require(not local.exists(),'This Root preparation may not repeat')
    delivery=read(BASE/'cuda_engineering_v1/SOURCE_DELIVERY_v2.json','ca6dc1614fd29364a185cb9ef9d5ba539a37d74d4879af9c2dc4d559639b87b0')
    api=read(BASE/'cuda_engineering_v1/RUNNER_API_v2.json','2721fcb02bf99051323f14b5afed17e7ca6eb29311739e1508cd09f2620bc237')
    require(delivery['runner_source_sha256']==RUNNER and delivery['core_source_sha256']==CORE,'Current reviewed runner and core')
    cpu=read(BASE/'root_warm_admission_v1/ROOT_CPU_ENGINEERING_GATE.json','a871b527b547eb5863f00ffc53f654b9faa79a8726ce11663a333b21707aa5e7')
    require(cpu['passed'] is True and cpu['core_source_sha256']==CORE,'Actual Root CPU gate')
    st=read(BASE/'root_warm_admission_v1/REMOTE_FIT_INPUT_STAGING_RECEIPT.json','579b3fc46f4ff47923b5eb45acc7cb0f18bc088bb6025ad3b30e6fd641ab9ae6')
    proposal=read(BASE/'MODEL_SELECTED_FOLLOWUP_MECHANISM_PROPOSAL.json',PROP)
    known=st['remote_result']['records'];require(len(known)==6 and st['remote_result']['passed'],'Actual six remote input copies')
    local.mkdir();expected={};sources={}
    # Copy only source and already reviewed metadata. Model/data files stay in
    # the18 hash-verified remote FIT-only files prepared independently.
    for n in ('feature_model.py','adaptation_engine.py'):
        p=BASE/'proposed_source_v1'/n;sources['core/'+n]=p
    for n in ('engineering_guard.py','cuda_engineering_runner.py'):
        item=delivery['files'][n];p=Path(item['path']);require(sha(p)==item['sha256'],'Current runner file '+n);sources['runner/'+n]=p
    sources.update({'metadata/PROPOSAL.json':BASE/'MODEL_SELECTED_FOLLOWUP_MECHANISM_PROPOSAL.json',
        'metadata/CPU_ACTUAL_AUDIT.json':BASE/'CPU_ACTUAL_FIT_STAGE0_AUDIT_v3.json',
        'metadata/CPU_GATE.json':BASE/'root_warm_admission_v1/ROOT_CPU_ENGINEERING_GATE.json'})
    require(digest({n:sha(sources['core/'+n]) for n in ('feature_model.py','adaptation_engine.py')})==CORE,'Exact core bytes')
    require(digest({n:sha(sources['runner/'+n]) for n in ('engineering_guard.py','cuda_engineering_runner.py')})==RUNNER,'Exact runner bytes')
    for rel,p in sources.items():
        dst=local/rel;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(p.read_bytes());expected[rel]=sha(dst)
        if p.suffix=='.py':compile(p.read_text('utf-8-sig'),str(p),'exec')
    common={'proposal_sha256':PROP,'core_source_sha256':CORE}
    frozen=dict(common,schema='supervised_adaptation_source_freeze_v1',purpose='cuda_engineering_only',
        source_hashes={rel:sha(p) for rel,p in sources.items() if rel.endswith('.py')},
        engineering_target_per_instance=2,total_actual_engineering_operations=42,scientific_updates_admitted=0,
        same_FIT_source_scope='Six exact original6000 terminal parents and official FIT-only input packets',
        CPU_gate=remote_ref('metadata/CPU_GATE.json',expected['metadata/CPU_GATE.json']),
        CUDA_execution_or_gate_passed=False,root_reviewed=True)
    hf=put(local/'metadata/ENGINEERING_SOURCE_FREEZE.json',frozen);expected['metadata/ENGINEERING_SOURCE_FREEZE.json']=hf
    scopes={}
    inputs=[]
    for b in proposal['warm_parent_boundaries']:
        r=next(v for v in known if (v['scope'],v['parent_arm'])==(b['scope'],b['parent_arm']))
        s=scopes.setdefault(b['scope'],{k:b['original_scope_binding'][k] for k in ('FIT_features_sha256','FIT_targets_sha256','ordered_FIT_ids_sha256')})
        s.setdefault('parents',{})[b['parent_arm']]={'checkpoint_sha256':b['local_terminal_checkpoint']['sha256'],
            'complete_state_sha256':b['complete_state_sha256_in_original_receipt']}
        require(r['inputs']['PARENT.pt']['sha256']==b['local_terminal_checkpoint']['sha256'],'Copied terminal parent exact')
        inputs.append(dict(scope=b['scope'],parent_arm=b['parent_arm'],parent_checkpoint=r['inputs']['PARENT.pt'],
            parent_complete_state_sha256=b['complete_state_sha256_in_original_receipt'],FIT_features=r['inputs']['features.pt'],
            FIT_targets=r['inputs']['targets.pt'],ordered_FIT_ids_sha256=b['original_scope_binding']['ordered_FIT_ids_sha256'],
            original_scope_binding=b['original_scope_binding'],original_study_binding=b['original_study_binding']))
    study=dict(common,schema='supervised_adaptation_study_contract_v1',kind='cuda_engineering',target_updates=2,
        scopes=scopes,arms=['identity_tether','identity_plain','marginal_tether','marginal_plain'],
        total_actual_engineering_operations=42,scientific_updates_admitted=0)
    hs=put(local/'metadata/ENGINEERING_STUDY.json',study);expected['metadata/ENGINEERING_STUDY.json']=hs
    refs={'freeze':remote_ref('metadata/ENGINEERING_SOURCE_FREEZE.json',hf),
          'study_contract':remote_ref('metadata/ENGINEERING_STUDY.json',hs),
          'CPU_gate':remote_ref('metadata/CPU_GATE.json',expected['metadata/CPU_GATE.json']),'CUDA_gate':None}
    engine_root=dict(common,schema='supervised_adaptation_root_admission_v1',status='ADMITTED',kind='cuda_engineering',
        target_updates=2,scopes=list(scopes),arms=study['arms'],permitted_devices=['cuda:0'],
        bound_refs={n:v['sha256'] for n,v in refs.items() if v is not None},
        aggregate_operations=42,scientific_updates_admitted=0,scope='Bounded engineering; does not authorize scientific6000.')
    hr=put(local/'metadata/ROOT_ENGINEERING_ADMISSION.json',engine_root);expected['metadata/ROOT_ENGINEERING_ADMISSION.json']=hr
    refs['root_admission']=remote_ref('metadata/ROOT_ENGINEERING_ADMISSION.json',hr)
    admissions=[]
    for scope in scopes:
        for arm in study['arms']:
            value=dict(common,schema='supervised_adaptation_admission_v1',kind='cuda_engineering',scope=scope,arm=arm,target_updates=2,refs=refs)
            rel='admissions/'+scope+'__'+arm+'.json';h=put(local/rel,value);expected[rel]=h
            admissions.append(dict(scope=scope,arm=arm,admission=remote_ref(rel,h)))
    manifest=dict(schema='bounded_actual_FIT_CUDA_engineering_manifest_v1',proposal=remote_ref('metadata/PROPOSAL.json',PROP),
        core_directory=str(ROOT/'source_release_v2/core'),core_source_sha256=CORE,
        cpu_actual_audit=remote_ref('metadata/CPU_ACTUAL_AUDIT.json',expected['metadata/CPU_ACTUAL_AUDIT.json']),
        inputs=inputs,admissions=admissions,output_directory=str(ROOT/'actual_cuda_engineering_attempt_v2'),
        runtime={'threads':2,'interop_threads':1,'expected_torch_version':'2.11.0+cu126','expected_numpy_version':'2.2.6',
            'expected_CUDA_runtime_version':'12.6','expected_visible_device_count':1,'device':'cuda:0'},
        budget=api['manifest_schema']['budget'])
    hm=put(local/'metadata/FIT_ONLY_ENGINEERING_MANIFEST.json',manifest);expected['metadata/FIT_ONLY_ENGINEERING_MANIFEST.json']=hm
    root_guard=dict(common,schema='bounded_actual_FIT_CUDA_Root_authorization_v1',status='ADMITTED',runner_source_sha256=RUNNER,
        manifest_sha256=hm,budget=manifest['budget'],permitted_devices=['cuda:0'],permitted_modes=['main','fresh_replay'],
        output_directory=manifest['output_directory'])
    hg=put(local/'metadata/ROOT_CUDA_ENGINEERING_AUTHORIZATION.json',root_guard);expected['metadata/ROOT_CUDA_ENGINEERING_AUTHORIZATION.json']=hg
    launch_code='''import os,sys,pathlib,json,time,psutil,runpy,hashlib
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
for name in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='2'
root=pathlib.Path(ROOT_LITERAL)
p=psutil.Process(os.getpid());argv=p.cmdline()
driver={'schema':'root_CUDA_engineering_actual_driver_v1','pid':p.pid,'create_time':p.create_time(),
 'executable':p.exe(),'argv':argv,'argv_sha256':hashlib.sha256(json.dumps(argv,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
 'actual_work_before_identity':0,'manifest_sha256':MANIFEST_SHA_LITERAL,'root_guard_sha256':GUARD_SHA_LITERAL,
 'scientific_updates_admitted':0,'engineering_updates_budget':42}
f=root/'ENGINEERING_DRIVER.json'
with f.open('x',encoding='utf8') as stream:json.dump(driver,stream,ensure_ascii=False,indent=2)
runner=root/'source_release_v2/runner/cuda_engineering_runner.py'
sys.path.insert(0,str(runner.parent))
sys.argv=[str(runner),'--manifest',str(root/'source_release_v2/metadata/FIT_ONLY_ENGINEERING_MANIFEST.json'),
 '--root-guard',str(root/'source_release_v2/metadata/ROOT_CUDA_ENGINEERING_AUTHORIZATION.json'),
 '--root-guard-sha256',GUARD_SHA_LITERAL]
runpy.run_path(str(runner),run_name='__main__')
'''.replace('ROOT_LITERAL',repr(str(ROOT))).replace('MANIFEST_SHA_LITERAL',repr(hm)).replace('GUARD_SHA_LITERAL',repr(hg))
    launcher=local/'root_identity_first_launcher.py';launcher.write_text(launch_code,encoding='utf8');compile(launch_code,str(launcher),'exec')
    expected[launcher.name]=sha(launcher)
    archive=local.parent/'CUDA_source_release_v2.zip';require(not archive.exists(),'No archive overwrite')
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED) as z:
        for rel in sorted(expected):z.write(local/rel,rel)
    plan=dict(schema='root_CUDA_engineering_deployment_plan_v1',root=str(ROOT),destination=str(ROOT/'source_release_v2'),
        archive_remote=str(ROOT/'CUDA_source_release_v2.zip'),archive_sha256=sha(archive),expected=expected,
        launcher_sha256=expected[launcher.name],root_guard_sha256=hg,manifest_sha256=hm,
        no_query_inputs=True,scientific_updates_admitted=0,actual_engineering_budget=42)
    put(local.parent/'CUDA_DEPLOYMENT_PLAN_v2.json',plan)
    if not a.launch:
        print(json.dumps({'prepared':True,'launched':False,'plan':str(local.parent/'CUDA_DEPLOYMENT_PLAN_v2.json')}));return
    helper=GPU/'remote.py';require(sha(helper)=='65031b1cdadfdf43fbee092c83b20cbef3579c490bbe9ff6f37b9b4562804bf2','Independent validated SSH helper')
    spec=importlib.util.spec_from_file_location('own_remote',helper);remote=importlib.util.module_from_spec(spec);spec.loader.exec_module(remote)
    preflight='from pathlib import Path\nassert not Path('+repr(plan['archive_remote'])+').exists()\nassert not Path('+repr(plan['destination'])+').exists()\nassert not Path('+repr(manifest['output_directory'])+').exists()\n'
    remote.run('/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B -',script=preflight,timeout=30)
    remote.upload(archive,plan['archive_remote'])
    stage='''import pathlib,hashlib,json,zipfile,subprocess,os
p=json.loads(PLAN_LITERAL);root=pathlib.Path(p['root']);dest=pathlib.Path(p['destination']);archive=pathlib.Path(p['archive_remote'])
assert hashlib.sha256(archive.read_bytes()).hexdigest()==p['archive_sha256'] and not dest.exists()
dest.mkdir(parents=True,exist_ok=False)
with zipfile.ZipFile(archive) as z:
 assert set(z.namelist())==set(p['expected'])
 for name in z.namelist():
  rel=pathlib.PurePosixPath(name);assert not rel.is_absolute() and '..' not in rel.parts
  target=dest/name;assert target.resolve().is_relative_to(dest.resolve());target.parent.mkdir(parents=True,exist_ok=True)
  with target.open('xb') as stream:stream.write(z.read(name))
  assert hashlib.sha256(target.read_bytes()).hexdigest()==p['expected'][name]
assert not (root/'ENGINEERING_DRIVER.json').exists()
launcher=dest/'root_identity_first_launcher.py'
env=dict(os.environ);env['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
log=(root/'engineering_v2.log').open('xb');err=(root/'engineering_v2.stderr').open('xb')
child=subprocess.Popen(['/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python','-X','utf8','-B',str(launcher)],
 stdin=subprocess.DEVNULL,stdout=log,stderr=err,env=env,start_new_session=True)
log.close();err.close()
print(json.dumps({'staged':True,'all_source_hashes_exact':True,'launched_pid':child.pid,
 'manifest_sha256':p['manifest_sha256'],'root_guard_sha256':p['root_guard_sha256'],
 'actual_GPU_result':None,'actual_scientific_updates':0,'actual_engineering_updates':None}))
'''.replace('PLAN_LITERAL',repr(json.dumps(plan,ensure_ascii=False)))
    response=remote.run('/home/ubuntu/ai_gt_gpu_20261003_venv/bin/python -X utf8 -B -',script=stage,timeout=30)
    v=json.loads(response.decode('utf8'));put(local.parent/'CUDA_ENGINEERING_LAUNCH_v2.json',dict(plan=plan,response=v,orchestrator_sha256=sha(__file__)))
    print(json.dumps({'launched':True,'pid':v['launched_pid'],'scientific_updates':0,'result':None}))

if __name__=='__main__':main()
