"""Bound source and aggregate completed observations; no labels/model loads."""
from pathlib import Path
import hashlib,json
ROOT=Path(r'D:\AI+钢铁2\research\20261002_until22');OUT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    rows=[]
    for eid in ('E304_FullAGOPLogFeatureMachine','E346_LearnedProjectionResponse'):
        for fold in ('dev0','dev1'):
            stem=eid+'__'+fold;jp=ROOT/'jobs'/(stem+'.json');rp=ROOT/'results'/(stem+'.json')
            j=json.loads(jp.read_text('utf-8'));r=json.loads(rp.read_text('utf-8'));assert r['status']=='completed'
            for k in ('fold','seed','source_hash','dataset_sha256','protocol_sha256','parent_recipe_hash'):assert j[k]==r[k]
            source=Path(j['source_directory']);frozen={}
            for name,value in j['source_files'].items():assert sha(source/name)==value;frozen[name]=value
            body=(source/j['module']).read_text('utf-8');assert 'fit_predict' in body
            cp=Path(r['curves_path']);curves=json.loads(cp.read_text('utf-8'));assert 'selection' in curves and 'refit' in curves
            rows.append(dict(job=stem,result_sha256=sha(rp),job_sha256=sha(jp),curve_sha256=sha(cp),
                frozen_sources=frozen,delta=r['score_delta_vs_same_local_parent']))
    feedback=Path(r'D:\AI+钢铁2\research\20261003_causal_reset\reviews\HEREDITY_ROOT_RESULT_REVIEW.json')
    report=dict(status='BOUNDED_FROZEN_SOURCE_COMPLETED_AUDIT',jobs=rows,heredity_feedback_sha256=sha(feedback),
        differences=dict(AGOP='Alternates fitted kernel gradients and outer-product metric; no inverse conditional covariance representation.',
            projection='Joint gradient projected univariate RBF response functions; random directions evolve with fit loss. No label slice covariance moment or fixed supervised subspace.',
            RNC='Earlier target-neighbor supervision uses contrasts/neighbor target geometry, not conditional predictor covariance; not claiming all archive files independently rebuilt.'),
        specific_novelty='Fit-only inverse residual-slice covariance directions precede a deterministic nonlinear residual head.',
        label_arrays_models_predictions_loaded=False,global_absence_proof=False)
    (OUT/'HISTORY_AUDIT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n','utf-8')
    print(json.dumps(dict(audited_jobs=len(rows),status=report['status'])))
if __name__=='__main__':main()
