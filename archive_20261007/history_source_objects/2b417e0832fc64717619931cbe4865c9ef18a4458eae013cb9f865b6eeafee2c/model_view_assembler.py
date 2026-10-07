"""Pure projection into the unchanged model guard's required document schemas.

Writes no live admission or passed gate. Views anchor a single worker freeze
and the canonical training projection, avoiding authority hash cycles.
"""
import argparse,hashlib,json
from pathlib import Path

def require(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,ensure_ascii=False,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def read(p,h):
    p=Path(p);require(p.is_absolute() and p.is_file() and not p.is_symlink() and sha(p)==h,'Physical input metadata identity')
    return json.loads(p.read_text('utf-8-sig'))

def project(freeze,freeze_ref,contract,kind='scientific_adaptation',budget=6000):
    require(kind in ('scientific_adaptation','cuda_engineering'),'Declared mode')
    require(type(budget) is int and (budget==6000 if kind=='scientific_adaptation' else 1<=budget<=16),'Fixed science or bounded engineering target')
    require(freeze['schema']=='warm_adaptation_source_freeze_v1' and freeze['status']=='valid' and freeze['simulation_only'] is False,'One reviewed source freeze')
    require('freeze_sha256' not in freeze['study_binding'] and 'root_live_admission' not in freeze and 'engine_admissions' not in freeze,'No self hash or later root authority dependency')
    full=dict(freeze['study_binding'],freeze_sha256=freeze_ref['sha256'])
    require(contract['study_binding']==full and contract['schema']=='warm_adaptation_study_contract_v1','Same source and study; no new algorithm contract')
    hashes={n:r['sha256'] for n,r in contract['source_files'].items()}
    require(hashes==freeze['source_hashes'] and digest(hashes)==full['source_bundle_sha256'],'Whole6 source graph equality')
    require(digest({k:hashes[k] for k in ('feature_model.py','adaptation_engine.py')})==full['model_bundle_sha256'],'Exact unchanged two-source model graph')
    for fk,ck in [('scopes','scopes'),('parent_bindings','parents'),('initial_state_bindings','initial_states'),('seeds','seeds')]:
        require(freeze[fk]==contract[ck],'Projection changes training facts '+fk)
    scopes={}
    for scope,s in contract['scopes'].items():
        parents={}
        for arm in ('marginal_ssl_frozen','identity_ssl_frozen'):
            p=contract['parents'][scope+'__'+arm]
            require(p['parent_arm']==arm and p['original_scope_binding']==s and p['inherited_SSL_steps']==p['inherited_head_steps']==6000,'Exact signed warm terminal ancestry')
            parents[arm]=dict(checkpoint_sha256=p['checkpoint']['sha256'],complete_state_sha256=p['complete_state_sha256'])
        scopes[scope]={k:s[k] for k in ('FIT_features_sha256','FIT_targets_sha256','ordered_FIT_ids_sha256')}
        scopes[scope]['parents']=parents
    training_projection=dict(study_binding=full,scopes=scopes,seeds=contract['seeds'],initial_states=contract['initial_states'],
        arms=['marginal_tether','marginal_plain','identity_tether','identity_plain'],stage='supervised_adaptation',target_updates=budget,kind=kind,
        total_new_scientific_updates=(72000 if kind=='scientific_adaptation' else 0))
    common=dict(proposal_sha256=full['proposal_sha256'],core_source_sha256=full['model_bundle_sha256'],
        worker_source_bundle_sha256=full['source_bundle_sha256'],worker_freeze=freeze_ref,
        whole_source_freeze_sha256=freeze_ref['sha256'],
        training_projection_sha256=digest(training_projection),kind=kind,target_updates=budget,
        authority_created=False,new_training_updates=0,passed_CPU_or_CUDA_gate_created=False)
    fv=dict(common,schema='supervised_adaptation_source_freeze_v1',source_hashes=hashes,
        old_root_closure_sha256=full['old_root_closure_sha256'],old_source_freeze_sha256=full['old_source_freeze_sha256'])
    sv=dict(common,schema='supervised_adaptation_study_contract_v1',scopes=scopes,seeds=contract['seeds'],
        arms=training_projection['arms'],stage='supervised_adaptation',inherited_SSL_steps=6000,inherited_head_steps=6000,
        checkpoint_points=[0,500,2000,6000] if kind=='scientific_adaptation' else [0,budget])
    return fv,sv,training_projection

def main():
    p=argparse.ArgumentParser();p.add_argument('--freeze',required=True);p.add_argument('--freeze-sha256',required=True)
    p.add_argument('--source-contract',required=True);p.add_argument('--source-contract-sha256',required=True)
    p.add_argument('--kind',choices=['scientific_adaptation','cuda_engineering'],default='scientific_adaptation');p.add_argument('--budget',type=int,default=6000)
    p.add_argument('--output-dir',required=True);a=p.parse_args();out=Path(a.output_dir)
    require(out.is_absolute() and not out.exists(),'Only new private view directory')
    f=read(a.freeze,a.freeze_sha256);c=read(a.source_contract,a.source_contract_sha256)
    fr=dict(path=a.freeze,sha256=a.freeze_sha256);fv,sv,projection=project(f,fr,c,a.kind,a.budget)
    out.mkdir(parents=True,exist_ok=False);refs={}
    for name,v in [('MODEL_FREEZE_VIEW.json',fv),('MODEL_STUDY_VIEW.json',sv),('TRAINING_PROJECTION.json',projection)]:
        dst=out/name;dst.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8');refs[name]=dict(path=str(dst),sha256=sha(dst))
    receipt=dict(schema='warm_adaptation_pure_model_view_assembly_v1',worker_freeze=fr,source_contract_input=dict(path=a.source_contract,sha256=a.source_contract_sha256),
        output=refs,training_projection_sha256=digest(projection),model_guard_core_unchanged=True,live_admission_created=False,
        passed_CPU_or_CUDA_gate_created=False,new_training_updates=0,query_truth_reads=0,
        DAG='Freeze nonself -> two projected model views -> one Root admission binding view/gate hashes -> final runtime contract and launch intents. Final contract may include Root refs; its training projection must match these views, and its file hash is deliberately absent from views.')
    dst=out/'ASSEMBLY_RECEIPT.json';dst.write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(path=str(dst),sha256=sha(dst)),ensure_ascii=False))

if __name__=='__main__':main()
