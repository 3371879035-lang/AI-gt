"""Materialize blind nested teacher capsules, without official dataset loading."""
from pathlib import Path
import json,shutil,argparse,time,ast,datetime
from common import read,save,sha,fingerprint,array_sha,ids_sha,module

ROOT=Path(__file__).resolve().parent
MATCHED=ROOT.parent/'matched_control'
ORIGINAL=Path('D:/AI+钢铁/research/overnight_20260930')

def check_hash(path,expected):
    if sha(path)!=expected:raise ValueError('Historical input changed '+str(path))

def prepare():
    import numpy as np
    from sklearn.model_selection import KFold
    if (ROOT/'SESSION.json').exists():raise RuntimeError('Already prepared; immutable session must not be rebuilt')
    inventorypath=ROOT.parent/'COMPOSED_RISK_CACHE_INVENTORY.json';inv=read(inventorypath);old=read(MATCHED/'SESSION.json')
    check_hash(MATCHED/'SESSION.json',inv['session_sha256'])
    protocolpath=ORIGINAL/'data/protocol.json';check_hash(protocolpath,inv['protocol_sha256']);protocol=read(protocolpath)
    if inv['counts']['inner']['nested_unique_missing_members']!=351 or inv['counts']['inner']['nested_unique_missing_canonical']!=27:raise ValueError('Inventory changed')
    snap=ROOT/'snapshot';snap.mkdir()
    for name in ('common.py','worker.py','controller.py','assemble.py','canonical_capsule.py','resource_gate.py'):
        ast.parse((ROOT/name).read_text(encoding='utf-8'));shutil.copyfile(ROOT/name,snap/name)
    dist=Path(old['snapshot'])/'distribution.py';check_hash(dist,old['warm_source_sha256']);shutil.copyfile(dist,snap/'distribution.py')
    for name in ('canonical_parent.py','legacy_parent_protocol.py'):shutil.copyfile(ORIGINAL/name,snap/name)
    manifest=read(ORIGINAL/'canonical_source/SOURCE_MANIFEST.json')
    for name,h in manifest.items():
        src=ORIGINAL/'canonical_source'/name;check_hash(src,h);dst=snap/'canonical_source'/name;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(src,dst)
    shutil.copyfile(ORIGINAL/'canonical_source/SOURCE_MANIFEST.json',snap/'canonical_source/SOURCE_MANIFEST.json')
    sources={p.relative_to(snap).as_posix():sha(p) for p in sorted(snap.rglob('*')) if p.is_file()}
    sessionpath=ROOT/'SESSION.json';jobs=[];folds=[];capsrows=[]
    for fold in ('dev0','dev1','dev2'):
        plan=old['plans'][fold];provider=next(r for r in plan['raw_plans'] if r['role']=='selection_valid');check_hash(provider['context'],provider['context_sha256'])
        with np.load(provider['context'],allow_pickle=False) as z:a={k:z[k].copy() for k in ['fit_x','fit_y','fit_ids','fit_idx','names']}
        A=a['fit_idx'];kf=KFold(protocol['parent_oof_splits'],shuffle=True,random_state=protocol['parent_oof_seed']);raw=[];nested=[]
        for k,(tr,qu) in enumerate(kf.split(A)):
            fit=A[tr];query=A[qu];role='OOF'+str(k);iw=next(w for w in inv['raw_worlds'] if w['stage']=='inner' and w['fold']==fold and w['role']==role)
            if fingerprint(fit.tolist())!=iw['fit_indices_sha256'] or fingerprint(query.tolist())!=iw['query_indices_sha256']:raise ValueError('Actual raw OOF role changed')
            rp=next(r for r in plan['raw_plans'] if r['role']=='selection_train_oof/inner'+str(k));check_hash(rp['context'],rp['context_sha256']);members=[]
            for entry in iw['present_members']:
                check_hash(entry['metadata_path'],entry['metadata_sha256']);check_hash(entry['weights_path'],entry['weights_sha256']);result=read(Path(entry['metadata_path']).parent/'RESULT.json')
                if result['status']!='completed' or result['source_hashes']!=old['sources']:raise ValueError('Raw reused member gate')
                check_hash(result['prediction_path'],result['prediction_sha256']);members.append({**entry,'prediction_path':result['prediction_path'],'prediction_sha256':result['prediction_sha256']})
            cm=iw['canonical_found'][0];cp=Path(cm['metadata_path']);check_hash(cp,cm['metadata_sha256']);models=cp.parent/'models';check_hash(models/'ARTIFACT_MANIFEST.json',cm['manifest_sha256'])
            raw.append(dict(role=role,fit_idx=fit.tolist(),query_idx=query.tolist(),context=rp['context'],context_sha256=rp['context_sha256'],members=members,
                canonical_metadata_path=str(cp),canonical_metadata_sha256=cm['metadata_sha256'],canonical_manifest_path=str(models/'ARTIFACT_MANIFEST.json'),canonical_manifest_sha256=cm['manifest_sha256'],canonical_models_path=str(models),canonical_identity=iw['canonical_identity']))
            calcoverage=[]
            for j,(ct,cq) in enumerate(kf.split(fit)):
                cfit=fit[ct];cquery=fit[cq];nrole=role+'/calibration'+str(j);nw=next(w for w in inv['nested_calibration_worlds'] if w['stage']=='inner' and w['fold']==fold and w['role']==nrole)
                if fingerprint(cfit.tolist())!=nw['fit_indices_sha256'] or fingerprint(cquery.tolist())!=nw['query_indices_sha256']:raise ValueError('Nested role differs from audited inventory')
                if np.intersect1d(cfit,cquery).size or np.intersect1d(np.r_[cfit,cquery],query).size:raise ValueError('Heldout row entered calibration teacher')
                capdir=ROOT/'capsules';capdir.mkdir(exist_ok=True);cap=capdir/(fold+'_'+nrole.replace('/','_')+'.npz')
                # Mapping preserves the actual ordered FIT rows. Only main-inner FIT labels are ever opened.
                loc={int(v):i for i,v in enumerate(A)};fi=np.array([loc[int(v)] for v in cfit]);qi=np.array([loc[int(v)] for v in cquery])
                np.savez_compressed(cap,fit_x=a['fit_x'][fi],fit_y=a['fit_y'][fi],fit_ids=a['fit_ids'][fi],fit_idx=cfit,query_x=a['fit_x'][qi],query_ids=a['fit_ids'][qi],query_idx=cquery,names=a['names'])
                csha=sha(cap);rolejobs=dict(members={});base=dict(fold=fold,stage='inner_nested_calibration',role=nrole,capsule=str(cap),capsule_sha256=csha,
                    fit_indices_sha256=fingerprint(cfit.tolist()),query_indices_sha256=fingerprint(cquery.tolist()),session=str(sessionpath),snapshot=str(snap),sources=sources)
                # Historical order and exact recipes, not a new seed/recipe search.
                for e in nw['missing_members']:
                    mjob=old['scientific_recipe']['jobs'][e['job_id']];ident=fingerprint(dict(job=mjob,fit_indices=cfit.tolist(),data=old['dataset_sha256'],source=old['warm_source_sha256']))
                    if ident!=e['identity']:raise ValueError('Nested exact member identity changed')
                    jid=fold+'_'+nrole.replace('/','_')+'_'+e['job_id'];jp=ROOT/'jobs'/(jid+'.json');save(jp,dict(**base,id=jid,kind='member',identity=ident,member_job=mjob,out=str(ROOT/'artifacts'/jid)));jobs.append(str(jp));rolejobs['members'][e['job_id']]=str(jp)
                cid=fold+'_'+nrole.replace('/','_')+'_canonical';jp=ROOT/'jobs'/(cid+'.json');save(jp,dict(**base,id=cid,kind='canonical',identity=nw['canonical_identity'],recipe_sha256=inv['canonical_recipe_sha256'],out=str(ROOT/'artifacts'/cid)));jobs.append(str(jp));rolejobs['canonical']=str(jp)
                nested.append(dict(role=nrole,raw_role=role,fit_idx=cfit.tolist(),query_idx=cquery.tolist(),capsule=str(cap),capsule_sha256=csha,jobs=rolejobs));calcoverage.extend(cquery.tolist());capsrows.append(dict(fold=fold,role=nrole,fit_rows=len(cfit),query_rows=len(cquery),capsule_sha256=csha,raw_heldout_physically_absent=True))
            if sorted(calcoverage)!=sorted(fit.tolist()) or len(set(calcoverage))!=len(fit):raise ValueError('Nested calibration coverage')
        folds.append(dict(fold=fold,provider=provider['context'],provider_sha256=provider['context_sha256'],fit_indices_sha256=fingerprint(A.tolist()),fit_ids_sha256=ids_sha(a['fit_ids']),fit_x_sha256=array_sha(a['fit_x']),raw_roles=raw,nested_roles=nested))
    if len(jobs)!=378 or len(set(jobs))!=378 or len(capsrows)!=27:raise ValueError('Finite missing-cache counts')
    s=dict(schema='strict_W07_inner_nested_cache_v1',root=str(ROOT),snapshot=str(snap),python='D:/python/python.exe',sources=sources,
        warm_source_sha256=old['warm_source_sha256'],dataset_sha256=old['dataset_sha256'],protocol=protocol,canonical_recipe_sha256=inv['canonical_recipe_sha256'],
        scientific_recipe=old['scientific_recipe'],jobs=jobs,job_sha256={p:sha(p) for p in jobs},folds=folds,required_job_count=378,
        resource=dict(max_local_workers=8,max_shared_workers=14,cpu_percent_max=92,free_RAM_GiB_min=3,threads_per_worker=1,priority='BelowNormal'),
        reused_member_count=117,reused_canonical_count=9,new_member_count=351,new_canonical_count=27,
        stop_at_epoch=datetime.datetime(2026,10,3,11,tzinfo=datetime.timezone(datetime.timedelta(hours=8))).timestamp(),
        original_689_or_selection_targets_read=False,teacher_query_labels_physically_absent=True,no_outer_training=True,
        inventory_path=str(inventorypath),inventory_sha256=sha(inventorypath),head_READY=False,cache_READY=False,
        prepared_epoch=time.time(),deadline='2026-10-03 11:00 Asia/Shanghai; root controls own task stopping')
    save(sessionpath,s)
    from common import verify_sources,capsule
    verify_sources(s)
    for jp in jobs: capsule(read(jp),s)
    cp=module('_prepare_canonical_recipe',snap/'canonical_parent.py');actual=cp.recipe_hash(cp.KIND,protocol)
    if actual!=inv['canonical_recipe_sha256']:raise ValueError('Unchanged canonical source recipe hash gate')
    gate=dict(status='PREPARED',session_path=str(sessionpath),session_sha256=sha(sessionpath),snapshot=str(snap),sources=sources,
        capsule_roles=27,all_378_capsule_schema_hash_roles_passed=True,raw_reuse_hashes_passed=True,member_exact_identity_passed=True,canonical_recipe_exact=True,
        query_labels_physically_absent=True,original_689_or_inner_query_targets_read=False,training_started=False,cache_READY=False,head_READY=False,
        reused_member_count=117,reused_canonical_count=9,new_member_count=351,new_canonical_count=27,checks_path=str(ROOT/'ENGINEERING_CHECKS.json'))
    save(ROOT/'PREPARED.json',gate);print(json.dumps(gate,ensure_ascii=False,indent=2))

if __name__=='__main__':prepare()
