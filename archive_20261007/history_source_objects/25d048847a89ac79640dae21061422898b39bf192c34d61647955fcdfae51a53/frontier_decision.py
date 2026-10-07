"""Independent model-authored bounded decision. No training or dispatch.

This is decision source, not a prediction model. Historical files are read-only;
only aggregate JSON metrics, curves and Python sources are read. No arrays,
labels, weights, official receipt scores, or active processes are accessed.
"""
from pathlib import Path
import hashlib
import json

OUTPUT = Path(__file__).resolve().parent
HISTORY = Path(r'D:\AI+钢铁2\research\20261002_until22')
CURRENT = Path(r'D:\AI+钢铁2\research\20261003_causal_reset')
FAMILIES = ('E272_ConditionalLaplaceNaturalResidual',
            'E282_CDFForestMixtureMedian',
            'E294_AttentionOrderedQuantileJointPC',
            'E298_AttentionOOFResidualQuantilePC')

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def decide(rows):
    # Negative observations rule out repeating these recipes only. They do not
    # establish an irreducible-noise floor or prohibit all future research.
    if not rows or any(r['status'] != 'completed' for r in rows):
        return {'decision': 'STOP_THIS_FRONTIER', 'reason': 'Incomplete evidence: no novelty or scientific decision authorized.'}
    return {'decision': 'STOP_THIS_FRONTIER',
            'reason': 'Distributional median/CDF/quantile supervision is already executed. No independently justified new mechanism survived this bounded audit.',
            'scope': 'This independent proposal branch only; does not stop pending D1 or the separately authored vicinal supervision branch.',
            'training_authorized': False, 'dispatch': [], 'candidate': False,
            'all_development_folds_reused': True,
            'noise_floor_established': False, 'exhaustive_architecture_search': False}

def audit():
    rows=[]
    for family in FAMILIES:
        for fold in ('dev0','dev1'):
            stem=family+'__'+fold
            rp=HISTORY/'results'/(stem+'.json');jp=HISTORY/'jobs'/(stem+'.json')
            r=json.loads(rp.read_text('utf-8'));j=json.loads(jp.read_text('utf-8'))
            assert r['status']=='completed'
            for key in ('source_hash','seed','fold','dataset_sha256','protocol_sha256','parent_recipe_hash'):
                assert r[key]==j[key], (stem,key)
            source=Path(j['source_directory'])
            checked={}
            for name, expected in j['source_files'].items():
                actual=digest(source/name)
                assert actual==expected,(stem,name)
                checked[name]=actual
            # Parse the actual frozen module, not just the proposal name.
            body=(source/j['module']).read_text('utf-8')
            assert 'fit_predict' in body
            cp=Path(r['curves_path']);curve=json.loads(cp.read_text('utf-8'))
            assert 'selection' in curve and 'refit' in curve
            rows.append(dict(job=stem,status=r['status'],result_sha256=digest(rp),
                job_sha256=digest(jp),curves_sha256=digest(cp),frozen_sources=checked,
                module=j['module'],source_bytes=len(body.encode('utf-8')),
                local_delta=r['score_delta_vs_same_local_parent'],
                selected_epoch=r['selected_settings'].get('epochs')))
    notes={}
    for path in (CURRENT/'SUPERVISOR.txt',CURRENT/'SETTINGS.json',CURRENT/'RESEARCH_PLAN.json',
                 CURRENT/'CURRENT_STATE.json',CURRENT/'REVIEW_LEDGER.json',
                 CURRENT/'reviews/POWER_ALGEBRA_ROOT_RESULT_REVIEW.json',
                 HISTORY/'REVIEW_18.json',HISTORY/'REVIEW_24.json',
                 Path(r'D:\AI+钢铁2\research\20261003_until11\REVIEW_LEDGER.json'),
                 Path(r'D:\AI+钢铁\research\overnight_breakthrough_20261003\deep_transformer\deep_model.py'),
                 Path(r'D:\AI+钢铁\research\overnight_breakthrough_20261003\deep_transformer\DELIVERY_ACTUAL_COMPLETED_RESULT_GATE.json')):
        notes[str(path)]=digest(path)
    report=dict(model_authored_decision=decide(rows),audit_rows=rows,context_hashes=notes,
        provenance='Actual aggregate completed result/curve JSON and frozen Python source hash verification; no model or label loading.',
        native_units=dict(tap_iron='t',tap_time_len='min'),
        historical_unit_label_correction='Older review prose calls native minutes seconds; no numeric conversion performed.',
        limitations=['Eight directly audited completed dev0/dev1 jobs from four older families; not all 106 jobs independently rebuilt.',
            'No raw prediction or metric recomputation because loading labels is disallowed.',
            'No completed RNC failure inferred from the earlier partial progress review; terminal gate/source are context only.',
            'D1 pending arms are not negative family events.',
            'No generalization or official-score claim; no new regression model is provided.'])
    (OUTPUT/'BOUNDED_STOP_AUDIT.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n','utf-8')
    return report

if __name__=='__main__':
    report=audit()
    print(json.dumps({'decision':report['model_authored_decision'],'audited_jobs':len(report['audit_rows'])},ensure_ascii=False))
