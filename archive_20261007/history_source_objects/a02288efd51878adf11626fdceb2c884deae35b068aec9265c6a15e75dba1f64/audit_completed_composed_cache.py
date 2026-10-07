"""Read-only root audit of completed strict inner teacher-cache artifacts."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json, os
import numpy as np
ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'baseline_recovery/composed_risk_v1'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    s=read(CACHE/'SESSION.json');ready=read(CACHE/'READY.json');done=read(CACHE/'COMPLETED.json')
    assert sha(CACHE/'SESSION.json')==ready['session_sha256']
    assert sha(CACHE/'READY.json')==done['ready_sha256']
    assert ready['sources']==done['source_hashes']==s['sources']
    for name,h in s['sources'].items():assert sha(Path(s['snapshot'])/name)==h
    assert len(s['jobs'])==len(set(s['jobs']))==done['completed']==done['required']==378
    assert sha(ready['data_output_gate_path'])==ready['data_output_gate_sha256']
    g=read(ready['data_output_gate_path'])
    assert g['passed'] and g['labels_read_by_assembler'] is False and g['outer_metrics_read'] is False
    jobs=[];capsules={};types={};bound_count=0
    for jp in s['jobs']:
        assert sha(jp)==s['job_sha256'][jp]
        j=read(jp);out=Path(j['out']);r=read(out/'RESULT.json')
        assert r['job_id']==j['id'] and r['status']=='completed'
        assert r['source_hashes']==s['sources'] and r['job_sha256']==sha(jp)
        assert r['capsule_sha256']==j['capsule_sha256'] and sha(j['capsule'])==j['capsule_sha256']
        assert r['saved_forward_exact'] is True
        for key,val in r.items():
            if key.endswith('_sha256') and key[:-7]+'_path' in r:
                assert sha(r[key[:-7]+'_path'])==val;bound_count+=1
        if r['kind']=='canonical':
            manifest=read(r['manifest_path'])
            for name,h in manifest['models'].items():assert sha(Path(r['models_path'])/name)==h;bound_count+=1
            assert r['query_labels_physically_absent'] and r['non_FIT_targets_are_NaN']
        if j['capsule'] not in capsules:
            with np.load(j['capsule'],allow_pickle=False) as z:
                assert set(z.files)=={'fit_x','fit_y','fit_ids','fit_idx','query_x','query_ids','query_idx','names'}
                capsules[j['capsule']]={'fit':set(map(int,z['fit_idx'])),'query':set(map(int,z['query_idx']))}
                assert not capsules[j['capsule']]['fit'] & capsules[j['capsule']]['query']
        types[r['kind']]=types.get(r['kind'],0)+1
        jobs.append({'id':j['id'],'RESULT_sha256':sha(out/'RESULT.json'),'kind':r['kind']})
    assert len(capsules)==27 and types=={'member':351,'canonical':27}
    folds=[]
    for f in s['folds']:
        with np.load(f['provider'],allow_pickle=False) as z:fit_order=z['fit_idx'].copy();fit_ids=z['fit_ids'].copy()
        main_fit=set(map(int,fit_order));raw={r['role']:r for r in f['raw_roles']}
        assert set.union(*(set(r['query_idx']) for r in raw.values()))==main_fit
        for n in f['nested_roles']:
            c=capsules[n['capsule']];a=set(raw[n['raw_role']]['fit_idx']);q=set(raw[n['raw_role']]['query_idx'])
            assert c['fit']==set(n['fit_idx']) and c['query']==set(n['query_idx'])
            assert c['fit']|c['query']==a and not (c['fit']|c['query']) & q and a|q==main_fit
        meta=read(CACHE/'assembled'/f['fold']/'OOF_PARENT.json')
        assert meta['row_coverage_once'] and meta['complete_calibrated_oof'] and meta['calibration_teacher_excludes_heldout_rows']
        assert meta['sources']==s['sources'] and sha(meta['parent_path'])==meta['parent_sha256']
        with np.load(meta['parent_path'],allow_pickle=False) as z:
            assert set(z.files)=={'fit_ids','fit_idx','parent'}
            assert np.array_equal(z['fit_idx'],fit_order) and np.array_equal(z['fit_ids'],fit_ids)
            assert z['parent'].shape==(len(fit_order),2) and np.isfinite(z['parent']).all() and (z['parent']>0).all()
        folds.append({'fold':f['fold'],'FIT_rows':len(fit_order),'nested_role_count':len(f['nested_roles']),'parent_sha256':meta['parent_sha256']})
    review={'at_UTC':datetime.now(timezone.utc).isoformat(),'root_scientific_review_completed':True,
        'stage_scope':'strict own-inner teacher cache, not new head training or performance confirmation',
        'jobs':jobs,'actual_job_count':378,'member_jobs':351,'canonical_jobs':27,'unique_blind_capsules':27,
        'all_bound_artifact_hashes_checked':True,'bound_file_checks':bound_count,'all_frozen_sources_exact':True,
        'nested_calibration_heldout_rows_excluded':True,'query_truth_read':False,'outer_truth_read':False,
        'saved_forward_exact_flags_verified_from_workers':True,'root_repeated_model_forward_count':0,
        'optimizer_calls':0,'teacher_cache_retrained':False,'folds':folds,'new_candidate_qualified':False,
        'limits':['FIT OOF teacher world 733/734 rows differs from full main-FIT query teacher size 1100/1101.',
                  'Warm expert is in-sample own-FIT; strict output OOF does not prove end-to-end episode honesty.',
                  'Artifact and role/hash closure is not a new efficacy result.']}
    p=CACHE/'reviewed_jobs.json';tmp=p.with_suffix('.root_partial');tmp.write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');os.replace(tmp,p)
    print(json.dumps({k:review[k] for k in ('actual_job_count','member_jobs','canonical_jobs','unique_blind_capsules','bound_file_checks','query_truth_read','optimizer_calls')}))
if __name__=='__main__':main()
