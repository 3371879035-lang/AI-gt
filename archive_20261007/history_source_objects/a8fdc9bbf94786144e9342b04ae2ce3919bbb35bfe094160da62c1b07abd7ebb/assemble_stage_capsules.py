"""Private source/FIT/parent capsules; no freeze, authority, training or metric reads."""
import argparse,hashlib,json,shutil,sys
from pathlib import Path,PurePosixPath

BASE=Path(r'D:\AI+钢铁\research\gpu_next_structure_scout_20261003\followup_model_proposal_v1')
OLD=BASE.parent/'feature_contrastive_v1'
RUN=OLD/'controller_v1/runtime_research_d13b0266d6154b1c8ba590b6c1661970'
RAW=OLD/'production_v1/stage_capsules_source_v1'
REMOTE=PurePosixPath('/home/ubuntu/ai_gt_gpu_20261003/feature_contrastive_v1_research_v1')
CORE='ef07ad263b0fbaaf474c10d0fb5f0b6e14140e7c21e3d799a0f5ceed116afda4'
def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
def read(p,h):
    require(sha(p)==h,'Verified input bytes');return json.loads(Path(p).read_text('utf-8-sig'))
def put(p,x):
    require(not p.exists(),'Never overwrite assembly');p.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')
    return dict(path=str(p),sha256=sha(p))
def copy_file(src,dst,expected):
    require(src.is_file() and not src.is_symlink() and sha(src)==expected,'Physical copied source/input identity '+str(src))
    shutil.copyfile(src,dst);require(sha(dst)==expected,'Copied bytes differ')
def mirrored(ref):
    raw=ref['path']
    if raw.startswith('/'):
        rel=PurePosixPath(raw).relative_to(REMOTE);p=RUN/'mirror'/Path(*rel.parts)
    else:p=Path(raw)
    require(p.resolve().is_relative_to(OLD.resolve()) and sha(p)==ref['sha256'],'Own mirrored artifact')
    return p

def main():
    p=argparse.ArgumentParser();p.add_argument('--output-dir',required=True);a=p.parse_args();out=Path(a.output_dir)
    require(out.is_absolute() and out.resolve().is_relative_to(BASE.resolve()) and not out.exists(),'Only new own private assembly')
    require(sys.flags.dont_write_bytecode and sys.flags.utf8_mode,'Dpython -X utf8 -B')
    sources={n:BASE/'proposed_source_v1'/n for n in ('feature_model.py','adaptation_engine.py')}
    sources.update(packet_contract=OLD/'production_v1/packet_contract.py')
    sources['packet_contract.py']=sources.pop('packet_contract')
    sources.update({n:BASE/'stage_runtime_v1'/n for n in ('research_worker.py','saved_audit.py')})
    sources['control_schema.py']=BASE/'controller_v1/control_schema.py'
    hashes={n:sha(path) for n,path in sources.items()}
    require(digest({n:hashes[n] for n in ('feature_model.py','adaptation_engine.py')})==CORE,'Keep completed ef07 mathematical source unchanged')
    proposal=read(BASE/'MODEL_SELECTED_FOLLOWUP_MECHANISM_PROPOSAL.json','3927c8b94ad26a80c06514f209b9a5c107e7e4755a1ecb19ade636edc71e5699')
    old=read(RUN/'snapshots/00000147.json','350279fb8c79f54c8060b31af3dc0903700b758d796959ec0c91ed9833390424')['state']['controller']['state']
    owner_gate=read(BASE/'CPU_ACTUAL_FIT_STAGE0_AUDIT_v3.json','b0c0fe1c6c10d0560d4ce1254b4a781194df9abcbb71ea520ad5b0bda69121fa')
    require(owner_gate['passed'] and owner_gate['source_sha256']==CORE and owner_gate['actual_FIT_optimizer_updates']==0,'Real stage0 CPU source proof')
    decoder_request=read(BASE/'CPU_ACTUAL_FIT_STAGE0_AUDIT_v3_states/SAVED_DECODER_REQUEST.json',sha(BASE/'CPU_ACTUAL_FIT_STAGE0_AUDIT_v3_states/SAVED_DECODER_REQUEST.json'))
    sys.path.insert(0,str(BASE/'proposed_source_v1'));import torch;import adaptation_engine as e
    require(not torch.cuda.is_initialized() and e.source_bundle_hash()==CORE,'No CUDA/model execution; actual core source')
    out.mkdir(parents=True,exist_ok=False);caps={};parents={};initials={};scopes={};state_refs={}
    for boundary in proposal['warm_parent_boundaries']:
        scope=boundary['scope'];parent_arm=boundary['parent_arm'];key=scope+'__'+parent_arm
        execution=old['chains'][key]['stage_receipts']['head:6000'];result=read(execution['worker_receipt_path'],execution['worker_receipt_sha256'])
        audit=read(execution['saved_audit_path'],execution['saved_audit_sha256'])
        require(audit['passed'] and audit['optimizer_updates']==0 and result['terminal_checkpoint']['sha256']==boundary['local_terminal_checkpoint']['sha256'],'Original real6000 saved parent')
        parent=dict(result={'path':execution['worker_receipt_path'],'sha256':execution['worker_receipt_sha256']},
            saved_audit={'path':execution['saved_audit_path'],'sha256':execution['saved_audit_sha256']},checkpoint=boundary['local_terminal_checkpoint'],
            complete_state_sha256=boundary['complete_state_sha256_in_original_receipt'],original_study_binding=result['study_binding'],
            original_scope_binding=result['scope_binding'],source_hashes=result['source_hashes'],parent_arm=parent_arm,seed=boundary['seed'],inherited_SSL_steps=6000,inherited_head_steps=6000)
        parents[key]=parent;scopes[scope]=result['scope_binding']
        newarm='marginal_tether' if parent_arm.startswith('marginal') else 'identity_tether'
        state_path=BASE/'CPU_ACTUAL_FIT_STAGE0_AUDIT_v3_states'/(scope+'__'+newarm)/'stage0.pt'
        record=next(x for x in decoder_request['records'] if x['scope']==scope and x['arm']==newarm)
        require(sha(state_path)==record['checkpoint']['sha256'],'Owner fresh saved stage0 identity')
        state=torch.load(state_path,map_location='cpu',weights_only=False)
        require(e.tree_hash(state)==record['state_sha256'] and state['step']==0 and state['binding']['source_sha256']==CORE,'Authenticated CPU stage0 complete state')
        initials[key]=dict(initial_model_sha256=e.tree_hash({'representation':state['model'],'head':state['head']}),
            head_moments_sha256=state['parent_provenance']['head_optimizer_sha256'],row_rng_sha256=e.tensor_hash(state['row_rng']),
            reference_cache_sha256=e.tensor_hash(state['reference_cache']),v0_sha256=e.tensor_hash(state['v0']),transformed_optimizer_sha256=e.tree_hash(state['optimizer']))
        state_refs[key]=dict(path=str(state_path),sha256=sha(state_path),complete_state_sha256=e.tree_hash(state))
        for kind in ('training','audit'):
            cap=out/'capsules'/key/kind;cap.mkdir(parents=True,exist_ok=False)
            for n,path in sources.items():copy_file(path,cap/n,hashes[n])
            src_files={'features.pt':RAW/scope/'head/features.pt','targets.pt':RAW/scope/'head/targets.pt',
                'PARENT.pt':Path(parent['checkpoint']['path']),'PARENT_RESULT.json':Path(parent['result']['path']),'PARENT_AUDIT.json':Path(parent['saved_audit']['path'])}
            expected={'features.pt':scopes[scope]['FIT_features_sha256'],'targets.pt':scopes[scope]['FIT_targets_sha256'],
                'PARENT.pt':parent['checkpoint']['sha256'],'PARENT_RESULT.json':parent['result']['sha256'],'PARENT_AUDIT.json':parent['saved_audit']['sha256']}
            if kind=='audit':
                src_files.update({'query.pt':RAW/scope/'head/query.pt','PARENT_QUERY_PREDICTION.npz':mirrored(result['prediction'])})
                expected.update({'query.pt':scopes[scope]['query_features_sha256'],'PARENT_QUERY_PREDICTION.npz':result['prediction']['sha256']})
            for n,path in src_files.items():copy_file(path,cap/n,expected[n])
            manifest=dict(schema='warm_adaptation_capsule_v1',kind=kind,scope=scope,parent_arm=parent_arm,source_hashes=hashes,files=expected)
            m=put(cap/'CAPSULE.json',manifest)
            require({x.name for x in cap.iterdir()}==set(hashes)|set(expected)|{'CAPSULE.json'},'Closed physical capsule inventory')
            caps[key+'__'+kind]=dict(path=str(cap),manifest_sha256=m['sha256'],file_count=len(hashes)+len(expected)+1)
    for scope in scopes:
        require(initials[scope+'__identity_ssl_frozen']['row_rng_sha256']==initials[scope+'__marginal_ssl_frozen']['row_rng_sha256'],'Real identical fold row generator across SSL parents')
    receipt=dict(schema='warm_adaptation_source_parent_capsule_assembly_v1',proposal_sha256='3927c8b94ad26a80c06514f209b9a5c107e7e4755a1ecb19ade636edc71e5699',
        source_hashes=hashes,source_bundle_sha256=digest(hashes),model_bundle_sha256=CORE,scopes=scopes,parent_bindings=parents,
        CPU_initial_state_bindings=initials,CPU_initial_state_refs=state_refs,CPU_initials_are_not_GPU_transition_proof=True,capsules=caps,
        physically_FIT_only_training_capsules=6,separate_query_feature_audit_capsules=6,
        training_capsule_files=12,audit_capsule_files=14,parent_tensor_state_reads=6,model_calls=0,optimizer_updates=0,backward_calls=0,
        query_truth_reads=0,source_files_mutated=False,new_scientific_freeze=False,new_live_admission=False,SSH_calls=0,
        assembler_sha256=sha(__file__))
    ref=put(out/'CAPSULE_ASSEMBLY.json',receipt);print(json.dumps(ref,ensure_ascii=False))

if __name__=='__main__':main()
