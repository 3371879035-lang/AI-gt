"""Read-only bounded completed source/result audit; standard library only."""
from pathlib import Path
import hashlib,json
ROOT=Path(r'D:\AI+钢铁2\research\20261002_until22')
OUT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    rows=[]
    for eid in ('E361_LearnedFieldPresence_MLP','E250_TargetSchemaTensorInteractions','E236_DirectSparseEvidenceInteractions'):
        for fold in ('dev0','dev1'):
            stem=eid+'__'+fold;jp=ROOT/'jobs'/(stem+'.json');rp=ROOT/'results'/(stem+'.json')
            j=json.loads(jp.read_text('utf-8'));r=json.loads(rp.read_text('utf-8'))
            assert r['status']=='completed'
            for k in ('fold','seed','source_hash','dataset_sha256','protocol_sha256','parent_recipe_hash'):assert j[k]==r[k]
            src=Path(j['source_directory']);frozen={}
            for name,value in j['source_files'].items():assert sha(src/name)==value;frozen[name]=value
            body=(src/j['module']).read_text('utf-8');assert 'fit_predict' in body
            cp=Path(r['curves_path']);curve=json.loads(cp.read_text('utf-8'));assert 'selection' in curve and 'refit' in curve
            rows.append(dict(job=stem,result_sha256=sha(rp),job_sha256=sha(jp),curve_sha256=sha(cp),
                             frozen_sources=frozen,module=j['module'],delta=r['score_delta_vs_same_local_parent']))
    report=dict(status='BOUNDED_COMPLETED_FROZEN_SOURCE_AUDIT',jobs=rows,
        source_mechanisms=dict(field_presence='22 field gates applied to inputs before one dense body; no explicit pair heads or hereditary pair gates.',
            tensor_anova='Shared rank CP factors; dense elementary symmetric sums over distinct pairs/triples; no learned pair-topology gate.',
            sparse_evidence='Fixed polynomial interaction columns with independent ARD posterior shrinkage; no nonlinear pair branch and no main-to-pair heredity.'),
        novelty_scope='Specific strong-heredity gate intervention on explicit pure neural pair residual graph; not new hard-concrete technique or new interaction concept.',
        all_history_exhaustively_rebuilt=False,raw_labels_models_predictions_loaded=False)
    (OUT/'HISTORY_AUDIT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n','utf-8')
    print(json.dumps({'audited_jobs':len(rows),'status':report['status']}))
if __name__=='__main__':main()
