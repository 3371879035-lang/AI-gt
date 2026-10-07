"""Pure canonical POSIX source facts, reviewed freeze/views, and final contract.

No model calls, query-truth reads, native operation, or approval fabrication.
The reviewed-freeze and final modes are callable only with actual Root files.
"""
import argparse,copy,hashlib,json,shutil,sys
from pathlib import Path,PurePosixPath
from model_view_assembler import project
BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
OLD=BASE.parent/'feature_contrastive_v1'
PROPOSAL='3927c8b94ad26a80c06514f209b9a5c107e7e4755a1ecb19ade636edc71e5699'
CORE='ef07ad263b0fbaaf474c10d0fb5f0b6e14140e7c21e3d799a0f5ceed116afda4'
ARMS=['marginal_tether','marginal_plain','identity_tether','identity_plain']
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p,h=None):
    p=Path(p);require(p.is_absolute() and p.is_file() and not p.is_symlink(),'Actual physical file')
    if h is not None:require(sha(p)==h,'Actual input hash')
    return json.loads(p.read_text('utf-8-sig'))
def put(p,v):
    require(not p.exists(),'Never overwrite earlier assembly')
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');return sha(p)
def ref(path,h):return {'path':str(path),'sha256':h}
def new_out(p):
    p=Path(p);require(p.is_absolute() and p.resolve().is_relative_to(BASE.resolve()) and not p.exists(),'Only new private assembly')
    p.mkdir(parents=True,exist_ok=False);return p
def root_path(value):
    p=PurePosixPath(value);require(p.is_absolute() and '..' not in p.parts and 'warm_adaptation' in p.name,'New own warm remote root');return p

def source_inputs(args):
    out=new_out(args.output_dir);remote=root_path(args.remote_root);uploads={}
    a=read(args.capsule_assembly,args.capsule_assembly_sha256)
    gpu=read(args.GPU_gate,args.GPU_gate_sha256)
    require(gpu['passed'] and gpu['schema']=='supervised_adaptation_CUDA_engineering_gate_v1' and gpu['core_source_sha256']==CORE and gpu['proposal_sha256']==PROPOSAL,'Actual current GPU core gate')
    require(gpu['actual_engineering_updates']==42 and gpu['scientific_updates']==0,'Engineering counts distinct')
    initials=gpu['GPU_initial_state_bindings'];require(set(initials)==set(a['parent_bindings']),'Six actual GPU initial states')
    def uploaded(local,destination):
        h=sha(local);destination=str(remote/destination);require(destination not in uploads or uploads[destination]==ref(local,h),'Duplicate remote destination')
        uploads[destination]=ref(local,h);return ref(destination,h)
    capmap={};parents=copy.deepcopy(a['parent_bindings']);sources={};controller_sources={}
    for key in parents:
        for kind in ('training','audit'):
            local=Path(a['capsules'][key+'__'+kind]['path']);dest=remote/'capsules'/key/kind
            for path in local.iterdir():
                require(path.is_file() and not path.is_symlink(),'Closed assembled capsule')
                uploaded(path,str(PurePosixPath('capsules')/key/kind/path.name))
            capmap[key+'__'+kind]={'path':str(dest),'manifest_sha256':a['capsules'][key+'__'+kind]['manifest_sha256']}
        cap=remote/'capsules'/key/'training'
        for field,name in [('result','PARENT_RESULT.json'),('saved_audit','PARENT_AUDIT.json'),('checkpoint','PARENT.pt')]:
            parents[key][field]=ref(cap/name,parents[key][field]['sha256'])
    sourcecap=Path(next(iter(a['capsules'].values()))['path'])
    for n,h in a['source_hashes'].items():
        sources[n]=uploaded(sourcecap/n,'code/'+n);require(sources[n]['sha256']==h,'Actual6 source identity')
    for n in ('control_schema.py','adaptation_controller.py','local_scorer.py'):
        controller_sources[n]=uploaded(BASE/'controller_v1'/n,'controller/'+n)
    # Exact old environment bytes; Root GPU v2 has independently observed same runtime.
    env=uploaded(OLD/'production_v1/ENVIRONMENT_CONTRACT.json','metadata/ENVIRONMENT_CONTRACT.json')
    er=read(OLD/'production_v1/ENVIRONMENT_CONTRACT.json')['runtime'];gr=gpu['CUDA_runtime']
    require(er['torch']==gr['torch_version'] and er['numpy']==gr['numpy_version'] and er['torch_cuda_runtime']==gr['CUDA_runtime_version'],'Measured new CUDA versions equal pinned environment')
    proposal=uploaded(BASE/'MODEL_SELECTED_FOLLOWUP_MECHANISM_PROPOSAL.json','metadata/PROPOSAL.json');require(proposal['sha256']==PROPOSAL,'Proposal immutable')
    closure=uploaded(OLD/'ROOT_FULL_SAVED_CURVE_SCIENTIFIC_CLOSURE.json','metadata/OLD_ROOT_CLOSURE.json')
    cpu=uploaded(BASE/'root_warm_admission_v1/ROOT_CPU_ENGINEERING_GATE.json','metadata/CPU_GATE.json')
    cudaref=uploaded(Path(args.GPU_gate),'metadata/CUDA_GATE.json')
    records=read(OLD/'production_v1/root_T2_references_v1/REFERENCE_RECORDS.json')
    t2=read(OLD/'production_v1/root_T2_references_v1/T2_REFERENCE_BINDINGS.json')
    for scope in t2:t2[scope]['root_reference_admission_sha256']=records[scope]['root_reference_admission']['sha256']
    # Metadata-only local binding projection: do not load, hash, copy, or transport truth arrays.
    oldmetrics=read(OLD/'production_v1/scientific_freeze_v1/LOCAL_ONLY_METRIC_BINDINGS.json')
    metrics={'schema':'warm_adaptation_local_metric_bindings_v1','simulation_only':False,
        'scopes':{s:{k:r[k] for k in ('path','sha256')} for s,r in oldmetrics['scopes'].items()}}
    metricsha=put(out/'LOCAL_ONLY_METRIC_BINDINGS.json',metrics)
    binding={'proposal_sha256':PROPOSAL,'model_bundle_sha256':CORE,'source_bundle_sha256':a['source_bundle_sha256'],
        'environment_sha256':env['sha256'],'old_root_closure_sha256':closure['sha256'],
        'old_source_freeze_sha256':'676684084b421be144cbab91e3daa8e637bf794f26e86ca850dcc8e360c17eab',
        'raw_coordinate_amendment_sha256':'04ef3a782073c6b993af44a115e5a12b69831e120811e1a422492c1728e74c45'}
    seeds={s:parents[s+'__identity_ssl_frozen']['seed'] for s in a['scopes']}
    contract={'schema':'warm_adaptation_study_contract_v1','simulation_only':False,'study_binding':binding,
        'scopes':a['scopes'],'seeds':seeds,'source_files':sources,'controller_source_files':controller_sources,'parents':parents,
        'initial_states':initials,'stage_capsules':{k:capmap[k+'__training'] for k in parents},
        'audit_capsules':{k:capmap[k+'__audit'] for k in parents},'environment_contract':env,'proposal':proposal,'old_root_closure':closure,
        'future_freeze':None,'parent_transition_admission':None,'root_live_admission':None,'max_workers':8,'threads_per_worker':2,
        'runtime_output_root':str(remote/'outputs'),'T2_reference_bindings':t2,'local_metric_bindings_sha256':metricsha,
        'engine_admissions':{s+'__'+arm:None for s in a['scopes'] for arm in ARMS}}
    # This is a draft and rejects worker/model/controller production guards.
    frozen={'schema':'warm_adaptation_source_freeze_v1','status':'DRAFT_NOT_AUTHORIZED','simulation_only':False,
        'study_binding':binding,'source_hashes':a['source_hashes'],'controller_source_hashes':{n:r['sha256'] for n,r in controller_sources.items()},
        'scopes':a['scopes'],'seeds':seeds,'parent_bindings':parents,'initial_state_bindings':initials,
        'stage_capsules':contract['stage_capsules'],'audit_capsules':contract['audit_capsules'],'environment_contract':env,
        'old_scientific_closure':closure,'root_source_review':None,'runtime_output_root':contract['runtime_output_root'],
        'max_workers':8,'threads_per_worker':2,'arms':ARMS,'target_step':6000,'checkpoint_points':[0,500,2000,6000],
        'total_new_updates':72000,'query_truth_in_workers':False,'official_reward':False}
    fsha=put(out/'FREEZE_DRAFT.json',frozen);csha=put(out/'CONTRACT_BASE.json',contract)
    facts={'schema':'warm_adaptation_source_review_inputs_v1','remote_root':str(remote),'proposal_sha256':PROPOSAL,'core_source_sha256':CORE,
        'source_hashes':a['source_hashes'],'study_binding':binding,'GPU_initials_actual_gate':ref(args.GPU_gate,args.GPU_gate_sha256),
        'CPU_gate':cpu,'CUDA_gate':cudaref,'contract_base':ref(out/'CONTRACT_BASE.json',csha),
        'freeze_draft':ref(out/'FREEZE_DRAFT.json',fsha),'local_metric_bindings':ref(out/'LOCAL_ONLY_METRIC_BINDINGS.json',metricsha),
        'local_reference_records':ref(OLD/'production_v1/root_T2_references_v1/REFERENCE_RECORDS.json',sha(OLD/'production_v1/root_T2_references_v1/REFERENCE_RECORDS.json')),
        'only_source_and_FIT_parent_feature_query_audit_uploads':True,'query_truth_files_read':0,'training_calls':0,
        'authority_created':False,'contract_base_not_yet_valid_production':True}
    fh=put(out/'SOURCE_REVIEW_INPUTS.json',facts);uh=put(out/'UPLOAD_PLAN_BASE.json',{'schema':'warm_adaptation_closed_source_staging_plan_v1','remote_root':str(remote),'files':uploads,'query_truth_or_metric_bindings_uploaded':False})
    print(json.dumps({'source_inputs':ref(out/'SOURCE_REVIEW_INPUTS.json',fh),'upload_plan':ref(out/'UPLOAD_PLAN_BASE.json',uh)},ensure_ascii=False))

def reviewed_freeze(args):
    out=new_out(args.output_dir);facts=read(args.source_inputs,args.source_inputs_sha256)
    review=read(args.root_source_review,args.root_source_review_sha256)
    require(review.get('passed') is True and review.get('source_hashes')==facts['source_hashes'] and review.get('study_binding')==facts['study_binding'],'Actual Root six-source nonself review required')
    remote=root_path(facts['remote_root']);f=read(facts['freeze_draft']['path'],facts['freeze_draft']['sha256']);c=read(facts['contract_base']['path'],facts['contract_base']['sha256'])
    require(f['status']=='DRAFT_NOT_AUTHORIZED' and f['root_source_review'] is None,'Untouched private draft')
    f['status']='valid';f['root_source_review']=ref(remote/'metadata/ROOT_SOURCE_REVIEW.json',args.root_source_review_sha256)
    h=put(out/'FREEZE.json',f);fr=ref(remote/'metadata/FREEZE.json',h)
    c['study_binding']=dict(c['study_binding'],freeze_sha256=h);c['future_freeze']=fr
    fv,sv,projection=project(f,fr,c)
    refs={}
    for n,v in [('MODEL_FREEZE_VIEW.json',fv),('MODEL_STUDY_VIEW.json',sv),('TRAINING_PROJECTION.json',projection)]:refs[n]=ref(remote/'metadata'/n,put(out/n,v))
    ch=put(out/'CONTRACT_PRE_ADMISSION.json',c)
    receipt={'schema':'warm_adaptation_reviewed_freeze_projection_v1','whole_freeze':fr,'model_views':refs,
        'training_projection_sha256':digest(projection),'contract_pre_admission':ref(out/'CONTRACT_PRE_ADMISSION.json',ch),
        'source_inputs':ref(args.source_inputs,args.source_inputs_sha256),'source_review':ref(args.root_source_review,args.root_source_review_sha256),
        'root_live_authority_created':False,'query_truth_reads':0,'training_calls':0}
    print(json.dumps(ref(out/'ASSEMBLY_RECEIPT.json',put(out/'ASSEMBLY_RECEIPT.json',receipt)),ensure_ascii=False))

def final_contract(args):
    out=new_out(args.output_dir);receipt=read(args.freeze_assembly,args.freeze_assembly_sha256)
    facts=read(receipt['source_inputs']['path'],receipt['source_inputs']['sha256']);remote=root_path(facts['remote_root'])
    c=read(receipt['contract_pre_admission']['path'],receipt['contract_pre_admission']['sha256'])
    live=read(args.root_live_admission,args.root_live_admission_sha256);transition=read(args.parent_transition,args.parent_transition_sha256)
    rootref=ref(remote/'metadata/ROOT_LIVE_ADMISSION.json',args.root_live_admission_sha256)
    trref=ref(remote/'metadata/PARENT_TRANSITION_ADMISSION.json',args.parent_transition_sha256)
    bound={'freeze':receipt['model_views']['MODEL_FREEZE_VIEW.json'],'study_contract':receipt['model_views']['MODEL_STUDY_VIEW.json'],
        'root_admission':rootref,'CPU_gate':facts['CPU_gate'],'CUDA_gate':facts['CUDA_gate']}
    require(live.get('schema')=='supervised_adaptation_root_admission_v1' and live.get('status')=='ADMITTED'
        and live.get('kind')=='scientific_adaptation' and live.get('target_updates')==6000 and live.get('study_binding')==c['study_binding']
        and live.get('live_launch_authorized') is True and live.get('bound_refs')=={k:r['sha256'] for k,r in bound.items() if k!='root_admission'},'One actual bound scientific Root admission')
    require(transition.get('passed') is True and transition.get('study_binding')==c['study_binding'] and transition.get('initial_states')==c['initial_states']
        and transition.get('parents_sha256')==digest(c['parents']) and live.get('parent_transition_admission_sha256')==trref['sha256'],'Actual same-parent GPU transition admission')
    c['parent_transition_admission']=trref;c['root_live_admission']=rootref
    c['engine_admissions']={scope+'__'+arm:{'schema':'supervised_adaptation_admission_v1','kind':'scientific_adaptation','arm':arm,'scope':scope,
        'proposal_sha256':PROPOSAL,'core_source_sha256':CORE,'target_updates':6000,'refs':bound} for scope in c['scopes'] for arm in ARMS}
    h=put(out/'STUDY_CONTRACT.json',c)
    r={'schema':'warm_adaptation_final_contract_assembly_v1','study_contract':ref(out/'STUDY_CONTRACT.json',h),
        'root_live_admission':rootref,'whole_freeze':receipt['whole_freeze'],'training_projection_sha256':receipt['training_projection_sha256'],
        'formal_schema_file_validation_pending_mirror':True,'Root_authority_created':False,'native_calls':0,'query_truth_reads':0,'training_calls':0}
    print(json.dumps(ref(out/'ASSEMBLY_RECEIPT.json',put(out/'ASSEMBLY_RECEIPT.json',r)),ensure_ascii=False))

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['source-inputs','reviewed-freeze','final-contract']);p.add_argument('--output-dir',required=True)
    for name in ['remote-root','GPU-gate','GPU-gate-sha256','capsule-assembly','capsule-assembly-sha256','source-inputs','source-inputs-sha256','root-source-review','root-source-review-sha256',
        'freeze-assembly','freeze-assembly-sha256','root-live-admission','root-live-admission-sha256','parent-transition','parent-transition-sha256']:p.add_argument('--'+name)
    a=p.parse_args();require(sys.flags.utf8_mode and sys.flags.dont_write_bytecode,'Dpython utf8 -B')
    {'source-inputs':source_inputs,'reviewed-freeze':reviewed_freeze,'final-contract':final_contract}[a.mode](a)
if __name__=='__main__':main()
