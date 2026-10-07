"""Frozen completed mechanism bindings; no data, label arrays or weights."""
from pathlib import Path
import hashlib,json
OUT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    roots=[(Path(r'D:\AI+钢铁2\research\20261003_until11'),('MECH_A0_AttentionNoInference','MECH_A1_AttentionExactJointPC'),'_'),
           (Path(r'D:\AI+钢铁2\research\20261002_until22'),('E353_ObservationJointPC_MLP',),'__')]
    rows=[]
    for root,ids,sep in roots:
        for eid in ids:
            for fold in ('dev0','dev1'):
                stem=eid+sep+fold;jp=root/'jobs'/(stem+'.json');rp=root/'results'/(stem+'.json')
                j=json.loads(jp.read_text('utf-8'));r=json.loads(rp.read_text('utf-8'));assert r['status']=='completed'
                for k in ('fold','seed','source_hash','dataset_sha256','protocol_sha256','parent_recipe_hash'):assert j[k]==r[k]
                src=Path(j['source_directory']);files={}
                for name,value in j['source_files'].items():assert sha(src/name)==value;files[name]=value
                body=(src/j['module']).read_text('utf-8');assert 'class' in body
                cp=Path(r['curves_path']);curve=json.loads(cp.read_text('utf-8'));assert 'selection' in curve and 'refit' in curve
                rows.append(dict(job=stem,module=j['module'],result_sha256=sha(rp),job_sha256=sha(jp),
                    curve_sha256=sha(cp),frozen_sources=files,delta=r['score_delta_vs_same_local_parent']))
    current=Path(r'D:\AI+钢铁2\research\20261003_causal_reset')
    feedback={str(current/'reviews'/n):sha(current/'reviews'/n) for n in ('HEREDITY_ROOT_RESULT_REVIEW.json','SLICE_COVARIANCE_ROOT_RESULT_REVIEW.json','REGIME_RISK_ROOT_RESULT_REVIEW.json')}
    report=dict(status='BOUNDED_COMPLETED_FROZEN_HISTORY_AUDIT',rows=rows,feedback_hashes=feedback,
        differences=dict(exact_pc='Attention-conditioned input/hidden/target quadratic consistency system; SPD exact solve plus clamped-target auxiliary. New source has no consistency energy or target-state clamp.',
            observation_pc='Masked input reconstruction and target-decoder agreement descent with line search. New map has no observed feature reconstruction, inference gradient, or auxiliary risk.',
            new='Cold nonlinear tanh fixed-input latent recurrence, orthogonal Cayley weight scaled below1, finite unroll and direct deployed physical loss.'),
        novelty_scope='Contractive tied nonlinear full-function map and supervised finite-depth intervention; no claim equilibrium, recurrence or Cayley primitive are new.',
        raw_data_labels_models_loaded=False,exhaustive_global_absence_proof=False)
    (OUT/'HISTORY_AUDIT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n','utf-8')
    print(json.dumps(dict(status=report['status'],audited_jobs=len(rows))))
if __name__=='__main__':main()
