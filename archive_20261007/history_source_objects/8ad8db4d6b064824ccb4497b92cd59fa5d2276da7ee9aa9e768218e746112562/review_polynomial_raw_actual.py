"""Record actual raw-access learning, approve one fixed causal formal pilot."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib
from freeze_batch import freeze
ROOT=Path(__file__).resolve().parent
D=ROOT/'line_mechanism/constructive_polynomial/raw_retention'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    a=json.loads((D/'ACTUAL_COMPACT.json').read_text('utf-8'))
    assert a['status']=='PASS_ACTUAL_WORKER_NOT_FORMAL_FROZEN'
    assert not a['outer_y_decoded'] and not a['outer_metrics_computed'] and a['outer_y_is_nan']
    assert a['module_sha256']==sha(D/'gmdh_model.py') and a['helper_sha256']==sha(D/'actual_engineering.py')
    curves={}
    for arm,r in a['arms'].items():
        assert r['curve_sha256']==sha(D/(arm+'_ACTUAL_CURVES.json'))
        assert r['model_sha256']==sha(D/(arm+'_ACTUAL_MODEL.json'))
        assert r['same_process_cold_bitwise'] and r['fresh_process_cold_bitwise'] and r['Iron_parent_bitwise']
        c=json.loads((D/(arm+'_ACTUAL_CURVES.json')).read_text('utf-8'))
        assert not c['outer_labels_used_for_selection']
        assert c['selected_settings']==r['chosen_settings']
        curves[arm]={s:[{k:v for k,v in row.items() if k!='diagnostics'} for row in c[s]] for s in ('selection','refit')}
    assert a['arms']['flat']['selection_graph']['layers'][0]==a['arms']['composed']['selection_graph']['layers'][0]
    for stage in ('selection_graph','refit_graph'):
        assert a['arms']['composed'][stage]['chosen'].startswith('L4_')
    diagnosis=('Restoring raw operands activates an actual four-layer selected polynomial function on both selection and refit. '
        'Inner Time MAE falls11.79055687 to10.43391452s relative to exact flat control, while refit MAE falls11.44266946 to9.75510256s. '
        'Refit polynomial regularity13.39593->11.13913->10.31143->9.43250 now beats affine11.35183. '
        'This is a representation/graph-access mechanism change, with capacity and candidate opportunities co-varying. '
        'It is still much weaker internally than the historical W07 function; no strong-parent, outer or official gain is claimed. '
        'One cheap unchanged twofold causal pilot is approved to establish actual matched-parent and control transfer, not a seed/ridge/layer scan. '
        'Regularity labels train topology and stopping; they are not unbiased validation. Query labels only report fixed algorithm metrics.')
    out=dict(status='ROOT_READ_ACTIVE_RAW_ACCESS_GRAPH_APPROVED_FIXED_TWO_FOLD_PILOT',
        time=datetime.now(timezone.utc).isoformat(),source_sha256=a['module_sha256'],actual_sha256=sha(D/'ACTUAL_COMPACT.json'),
        actual=a,curve_scalar_review=curves,diagnosis=diagnosis,new_candidate=False,official_gain=False,
        engineering_outer_scored=False,formal_outer_evaluation='Only final metrics after fixed algorithm selection/refit; not NaN engineering claim.')
    (ROOT/'reviews/POLYNOMIAL_RAW_RETENTION_ACTUAL_ROOT_REVIEW.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n','utf-8')
    p=ROOT/'RESEARCH_PLAN.json';plan=json.loads(p.read_text('utf-8'))
    plan['latest_causal_followup']=dict(status='RAW_ACCESS_ACTIVE_APPROVED_TWO_FOLD_CAUSAL_PILOT',new_candidate=False,
        actual_review='reviews/POLYNOMIAL_RAW_RETENTION_ACTUAL_ROOT_REVIEW.json',fixed_recipe='8/4/ridge1e-6, no sweep')
    plan['current_structural_depth']='B17 independent fit-internal selected polynomial DAG; raw-access mechanism child'
    plan['polynomial_raw_access_feedback']=diagnosis
    p.write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n','utf-8')
    settings=json.loads((ROOT/'SETTINGS.json').read_text('utf-8'))
    assert datetime.now(timezone.utc)<datetime.fromisoformat(settings['dispatch_deadline_utc'])
    arms=[('GMDH_R0_Flat','flat'),('GMDH_R1_RawRetainingRecursion','composed')]
    candidates=[dict(experiment_id=e,module='gmdh_model.py',config=dict(arm=arm),
        family='fit_internal_selected_polynomial_raw_access',order=1700+i,estimated_seconds=5,
        exact_control=None if i==0 else arms[0][0],research_parent='actual v1 suppression and v2 raw-access bottleneck',
        causal_change='Independent physical-Time quadratic DAG; raw operands eligible beside preceding retained8; exact first-layer flat control. More candidate opportunities/capacity co-vary; no parent Time input.') for i,(e,arm) in enumerate(arms)]
    freeze(candidates,{'gmdh_model.py':D/'gmdh_model.py'},'B17_raw_retaining_polynomial','structural_child')
if __name__=='__main__':main()
