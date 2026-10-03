"""Stdlib-only immutable feedback audit. No predictor, runtime, targets or fit."""
from pathlib import Path
import ast, hashlib, json, math

ROOT=Path(r'D:\AI+钢铁2\research\20261003_causal_reset')
HERE=Path(__file__).resolve().parent
OLD=ROOT/'model_dream/after_leaf_competition_feedback'
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def finite_tree(v):
    if isinstance(v,float): assert math.isfinite(v)
    elif isinstance(v,dict):
        for x in v.values(): finite_tree(x)
    elif isinstance(v,list):
        for x in v: finite_tree(x)
def main():
    bindings=[];records={};contracts=[]
    def bind(p):
        data=p.read_bytes();bindings.append(dict(path=str(p),sha256=hashlib.sha256(data).hexdigest(),bytes=len(data)));return data
    for p in sorted((OLD/'actual_engineering/REPORTS').rglob('*.json')):
        bind(p);v=read(p);finite_tree(v);records[p.relative_to(OLD).as_posix()]=v
    review=read(ROOT/'reviews/ADAPTIVE_HINGE_ROOT_ENGINEERING_RESULT_REVIEW.json');bind(ROOT/'reviews/ADAPTIVE_HINGE_ROOT_ENGINEERING_RESULT_REVIEW.json')
    oldhistory=read(OLD/'HISTORY_BINDINGS.json');bind(OLD/'HISTORY_BINDINGS.json');bind(OLD/'ACTUAL_HISTORY.json')
    for entry in oldhistory['nearest_actual_sources']:
        p=Path(entry['path']);assert digest(p)==entry['sha256'];ast.parse(bind(p).decode('utf-8-sig'))
    for p in [OLD/'adaptive_hinge.py',OLD/'PROPOSAL.json',OLD/'MODEL_DECISION.md']:
        bind(p)
    ast.parse((OLD/'adaptive_hinge.py').read_text(encoding='utf-8-sig'))
    for entry in oldhistory['primary']['primary_sources']:
        p=OLD/entry['path'];assert digest(p)==entry['sha256'];bind(p)
    reviews={}
    for p in sorted((ROOT/'reviews').glob('*ROOT*REVIEW.json')):
        if any(s in p.name for s in ('LEAF_COMPETITION','FOREST_CASCADE','HODGE_POTENTIAL','MEDIAN_MEMORY','RESPONSE_TRANSPORT','BERNSTEIN','LOCAL_RFM','PHYSICAL_CURVATURE','INPUT_DEFORMATION','SOBOLEV','CONTRACTIVE_DEPTH')):
            bind(p);reviews[p.name]=read(p)
    arms={};row_count=0
    for arm in ('additive','interaction'):
        base='actual_engineering/REPORTS/'+arm+'/'
        report=records[base+'REPORT.json'];curves={s:records[base+s+'_curves.json']['curves'] for s in ('selection','refit')}
        assert report['same_process_bitwise'] and report['fresh_process_bitwise'] and report['Iron_bitwise']
        assert not report['outer_targets_decoded'] and not report['outer_scored']
        assert report['source_before_after_equal']
        for domain,v in report['actual_domains'].items(): assert v['positivity_clamp_fraction']==0 and v['zero_query_support_terms']==0
        for stage,rows in curves.items():
            assert isinstance(rows,list);row_count+=len(rows)
            for row in rows:
                cert=row['solver_certificate'];assert cert['max_primal_violation']<2e-7 and cert['dual_gap_abs']<2e-7 and cert['objective_abs_agreement']<2e-7
                print(arm,stage,row['epoch'],row['diagnostics']['basis_terms'],row['fit_time_mae_min'],row.get('selection_time_mae_min'),row['LP_calls'])
        arms[arm]=dict(selected=report['selected_settings'],selected_inner_min=report['selected_inner_min'],parent_inner_min=report['selection_W07_inner_min'],curves=curves,domains=report['actual_domains'],FD=report['actual_frozen_function_FD'],resources=report['phase_reports'],cold={k:report[k] for k in ('same_process_bitwise','fresh_process_bitwise','Iron_bitwise')})
        contracts.extend([arm+'_cold',arm+'_no_outer_labels',arm+'_all_domains_support_floor',arm+'_all_curve_certificates'])
    a=arms['additive']['curves']['selection'];b=arms['interaction']['curves']['selection']
    for step in range(9): assert a[step]['fit_time_mae_min']==b[step]['fit_time_mae_min'] and a[step]['selection_time_mae_min']==b[step]['selection_time_mae_min']
    for step in (9,12,25): assert b[step]['selection_time_mae_min']<a[step]['selection_time_mae_min'] and b[step]['diagnostics']['basis_terms']==a[step]['diagnostics']['basis_terms'] and b[step]['LP_calls']==a[step]['LP_calls']
    assert review['actual_worker_fits']==4 and review['actual_LP_calls']==1018 and review['actual_structural_transitions']==106
    contracts.extend(['common_path_through8','matched_clock_interaction_improvement','exact_finite_actual_counts','nearest_sources_immutable','primary_source_immutable'])
    proposal=dict(status='REASONED_STOP_NO_NEW_FIT_PROPOSED',scientific_recipe=None,actual_fit_budget=0,formal_fit_budget=0,source_only=True,query_labels=False,official_reward=False,candidate=False,
      retained_evidence='Conditional interactions improve this cold dictionary at matched clocks; certificates support only fixed-dictionary optimum.',
      unresolved='Axis-aligned approximation, greedy screening, supervision origin and representation all remain confounded. Fit and inner errors are both high, not proof of noise or convergence.',
      rejected_rescues=['More terms/degrees/shortlist/knots: capacity/search sweep','LAD-driven alternative shortlist: objective alignment remains an algorithmic rescue without evidence that discarded candidates carry missing relation','Oblique hinge projections: already learned-oblique Bernstein/ridge/metric coverage, not unambiguously new here','Physical pressure/fuel/quality ratios: exact old parent sources already cover them','Parent residual or frozen-weight starting point: prior residual and function-transfer coverage; no new isolated missing relationship identified'],
      next_engineering_boundary='No gate or real worker requested. Reopen only with an explicit different representation/supervision/origin hypothesis and exact counterfactual, source history audit and finite root-reviewed gate. Lack of prior gain is not a reason to reject a genuinely different mechanism.',
      author_boundary='Primary py-earth parent/conditional-knot MSE growth and GCV pruning read; reproducing its full capacity or GCV would change multiple dimensions, not an identified missing cause. No universal genetic-AST coverage claim.')
    evidence=dict(status='FULL_JSON_PARSED_HASH_BOUND',bindings=bindings,actual_json_files=len(records),complete_curve_rows=row_count,arms=arms,review=review,relevant_reviews=reviews,nearest_history=oldhistory)
    for name,v in [('HISTORY_BINDINGS.json',evidence),('PROPOSAL.json',proposal),('CONTRACT_REPORT.json',dict(status='PASS',count=len(contracts),contracts=contracts,synthetic_fit_calls=0,actual_fit_calls=0,numerical_runtime_imported=False))]:
        (HERE/name).write_text(json.dumps(v,ensure_ascii=False,indent=2),encoding='utf-8')
    files=[p for p in HERE.iterdir() if p.is_file() and p.name!='SOURCE_MANIFEST.json']
    (HERE/'SOURCE_MANIFEST.json').write_text(json.dumps({p.name:digest(p) for p in files},indent=2),encoding='utf-8')
    print(json.dumps(dict(status=proposal['status'],contracts=len(contracts),complete_curve_rows=row_count,bound_files=len(bindings))))
if __name__=='__main__': main()
