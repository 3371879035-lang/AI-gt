"""Read-only cache/role feasibility inventory; does not fit or infer a model."""
from pathlib import Path
import hashlib,json,importlib.util,sys,statistics,time
ROOT=Path(__file__).resolve().parent
MATCH=ROOT/'matched_control'
RESEARCH=ROOT.parents[1]
DATA=RESEARCH/'overnight_20260930/data'
NIGHT=RESEARCH/'overnight_20261001'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def fp(v):return hashlib.sha256(json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def main():
    import numpy as np
    from sklearn.model_selection import KFold
    session=read(MATCH/'SESSION.json');protocol=read(DATA/'protocol.json');recipe=session['scientific_recipe']
    require= lambda v,s: None if v else (_ for _ in ()).throw(AssertionError(s))
    require(read(MATCH/'independent_audit/AUDIT_COMPLETED.json')['passed'],'Independent matched audit required')
    inventory={};teacher_seconds=[]
    def add_model(meta_path,weights_path):
        m=read(meta_path)
        require(sha(weights_path)==m['weights_sha256'] and m['source_sha256']==session['warm_source_sha256'],'Actual cached member source/tensor binding')
        require(not m['evaluation_labels_used'],'Actual cached member excludes evaluation labels')
        inventory[m['identity']]=dict(metadata_path=str(meta_path),weights_path=str(weights_path),metadata_sha256=sha(meta_path),weights_sha256=m['weights_sha256'],fit_rows=len(m['fit_idx']))
    for path in session['teacher_jobs']:
        j=read(path);r=read(Path(j['out'])/'RESULT.json');add_model(r['metadata_path'],r['weights_path']);teacher_seconds.append(r['elapsed_seconds'])
    for mpath in (NIGHT/'cache/w07_members').glob('*/MODEL.json'):add_model(mpath,mpath.parent/'weights.pt')
    spec=importlib.util.spec_from_file_location('_feasibility_canonical_engine',RESEARCH/'overnight_20260930/canonical_parent.py')
    cp=importlib.util.module_from_spec(spec);spec.loader.exec_module(cp)
    canonical_recipe=cp.recipe_hash(cp.KIND,protocol)
    canonical_roots=[DATA/'canonical_fits',NIGHT/'cache/canonical_data/canonical_fits']
    canonical_seconds=[]
    for root in canonical_roots:
        for p in root.glob('*/FIT.json'):
            z=read(p)
            if z.get('runtime_seconds') is not None:canonical_seconds.append(z['runtime_seconds'])
    def partition(rows):
        rows=np.asarray(rows,dtype=np.int64)
        return [(rows[a],rows[b]) for a,b in KFold(protocol['parent_oof_splits'],shuffle=True,random_state=protocol['parent_oof_seed']).split(rows)]
    def world(stage,fold,role,fit,query):
        missing=[];present=[]
        for jid,job in recipe['jobs'].items():
            identity=fp(dict(job=job,fit_indices=fit.tolist(),data=session['dataset_sha256'],source=session['warm_source_sha256']))
            if identity in inventory:present.append(dict(job_id=jid,identity=identity,**inventory[identity]))
            else:missing.append(dict(job_id=jid,identity=identity,expected_metadata_path=str(NIGHT/'cache/w07_members'/identity[:24]/'MODEL.json'),seed=job['seed']))
        cid=cp.fingerprint(dict(fit=fit.tolist(),query=query.tolist(),dataset=session['dataset_sha256'],recipe=canonical_recipe))
        found=[]
        for cr in canonical_roots:
            p=cr/cid[:24]/'FIT.json'
            if p.exists():
                cm=read(p);require(cm['identity']==cid and sha(p.parent/'prediction.npy')==cm['prediction_sha256'] and sha(p.parent/'models/ARTIFACT_MANIFEST.json')==cm['models_manifest_sha256'],'Existing exact canonical scope')
                found.append(dict(metadata_path=str(p),metadata_sha256=sha(p),prediction_sha256=cm['prediction_sha256'],manifest_sha256=cm['models_manifest_sha256']))
        return dict(stage=stage,fold=fold,role=role,fit_rows=len(fit),query_rows=len(query),fit_indices_sha256=fp(fit.tolist()),query_indices_sha256=fp(query.tolist()),fit_query_disjoint=not bool(set(fit.tolist())&set(query.tolist())),member_present=len(present),member_missing=len(missing),present_members=present,missing_members=missing,canonical_identity=cid,canonical_present=bool(found),canonical_found=found,canonical_expected_path=str(canonical_roots[0]/cid[:24]))
    raw=[];nested=[];fold_records=[]
    for fold,plan in session['plans'].items():
        main=np.load(plan['raw_plans'][0]['context'],allow_pickle=False);inner_fit=main['fit_idx']
        outer=np.load(plan['outer_context'],allow_pickle=False);outer_fit=outer['fit_idx']
        for stage,scope in [('inner',inner_fit),('outer',outer_fit)]:
            pairs=partition(scope)
            for k,(fit,query) in enumerate(pairs):
                raw.append(world(stage,fold,'OOF'+str(k),fit,query))
                for j,(calfit,calquery) in enumerate(partition(fit)):
                    nested.append(world(stage,fold,'OOF'+str(k)+'/calibration'+str(j),calfit,calquery))
        fold_records.append(dict(fold=fold,inner_fit_rows=len(inner_fit),outer_fit_rows=len(outer_fit),inner_fit_indices_sha256=fp(inner_fit.tolist()),outer_fit_indices_sha256=fp(outer_fit.tolist())))
    # Cache metadata proves reusable scopes, not numerical/trajectory equivalence
    # of prospective missing models. No targets, predictions or tensors loaded.
    def count(stage):
        rr=[z for z in raw if z['stage']==stage];nn=[z for z in nested if z['stage']==stage]
        return dict(raw_worlds=len(rr),raw_member_present=sum(z['member_present'] for z in rr),raw_member_missing=sum(z['member_missing'] for z in rr),raw_canonical_present=sum(z['canonical_present'] for z in rr),raw_canonical_missing=sum(not z['canonical_present'] for z in rr),nested_worlds=len(nn),nested_member_present=sum(z['member_present'] for z in nn),nested_member_missing=sum(z['member_missing'] for z in nn),nested_unique_missing_members=len({m['identity'] for z in nn for m in z['missing_members']}),nested_canonical_present=sum(z['canonical_present'] for z in nn),nested_canonical_missing=sum(not z['canonical_present'] for z in nn),nested_unique_missing_canonical=len({z['canonical_identity'] for z in nn if not z['canonical_present']}))
    counts={s:count(s) for s in ('inner','outer')}
    measured=dict(teacher_count=len(teacher_seconds),teacher_elapsed_seconds_sum=sum(teacher_seconds),teacher_elapsed_seconds_median=statistics.median(teacher_seconds),teacher_elapsed_seconds_mean=statistics.mean(teacher_seconds),canonical_metadata_count=len(canonical_seconds),canonical_elapsed_seconds_median=statistics.median(canonical_seconds),canonical_elapsed_seconds_mean=statistics.mean(canonical_seconds))
    for stage,c in counts.items():
        c['rough_CPU_seconds_using_measured_mean']=c['nested_member_missing']*measured['teacher_elapsed_seconds_mean']+c['nested_canonical_missing']*measured['canonical_elapsed_seconds_mean']
        c['rough_wall_minutes_at_2_workers_no_contention']=c['rough_CPU_seconds_using_measured_mean']/120
    payload=dict(schema='actual_C063_composed_risk_feasibility_v1',assessed_epoch=time.time(),source_sha256=sha(__file__),session_sha256=sha(MATCH/'SESSION.json'),data_sha256=session['dataset_sha256'],protocol_sha256=session['protocol_sha256'],matched_independent_review_sha256=sha(MATCH/'independent_audit/AUDIT_REVIEW.json'),status='strict_complete_calibrated_W07_OOF_requires_missing_nested_calibration',new_training_started=False,new_inference_started=False,targets_read=False,private_model_tensors_loaded=False,raw_worlds=raw,nested_calibration_worlds=nested,counts=counts,folds=fold_records,measured_cost_evidence=measured,canonical_recipe_sha256=canonical_recipe)
    (ROOT/'COMPOSED_RISK_CACHE_INVENTORY.json').write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print(json.dumps(dict(counts=counts,measured_cost_evidence=measured,training_started=0,targets_read=False),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
