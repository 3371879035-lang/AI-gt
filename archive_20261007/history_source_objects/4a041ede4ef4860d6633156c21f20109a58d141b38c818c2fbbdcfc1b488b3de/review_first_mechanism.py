"""One complete causal family event, never count seeds as separate decisions."""
from pathlib import Path
import hashlib,json
from runner import ROOT,put,sha,now
from research_policy import diagnose,prefix_replay
def main():
    ids=[f'RESET_R{a}_{name}_dev{f}' for a,name in [(0,'Replacement'),(1,'ResidualFunction')] for f in (0,1)]
    results={i:json.loads((ROOT/'results'/(i+'.json')).read_text('utf-8')) for i in ids}
    if any(r['status']!='completed' for r in results.values()):raise ValueError('Incomplete family')
    rows=[];bindings=[]
    for fold in ('dev0','dev1'):
        c=results['RESET_R0_Replacement_'+fold];r=results['RESET_R1_ResidualFunction_'+fold]
        assert c['source_hash']==r['source_hash'] and c['dataset_sha256']==r['dataset_sha256'] and c['parent_recipe_hash']==r['parent_recipe_hash']
        curve=json.loads(Path(r['curves_path']).read_text('utf-8'))
        rows.append(dict(fold=fold,control_outer_Time_MAE=c['metrics']['mae'][1],residual_outer_Time_MAE=r['metrics']['mae'][1],
            residual_fit_Time_MAE=r['train_metrics']['mae'][1],W07_outer_Time_MAE=r['parent_metrics']['mae'][1],
            residual_delta_vs_exact_control=r['metrics']['score']-c['metrics']['score'],residual_delta_vs_W07=r['score_delta_vs_same_local_parent'],
            selection_inner_Time_MAE=r['selection_metrics']['mae'][1],accepted_layers=[len([x for x in row['diagnostics']['layers'] if x.get('accepted')]) for stage in ('selection','refit') for row in curve[stage]]))
    for i,r in results.items():
        bindings.append(dict(job=i,result_sha256=sha(ROOT/'results'/(i+'.json')),curve_sha256=sha(r['curves_path']),source_hash=r['source_hash']))
    event=dict(event_id='RESET_B01_complete_family',family='retained_complete_residual_function',problem_id='P2',expected_folds=['dev0','dev1'],completed_folds=['dev0','dev1'],
        evidence_valid=True,training_matches_serving=True,deployed_prediction_moves=True,mechanism_changed=True,fit_improved=True,
        mean_delta_vs_exact_control=sum(x['residual_delta_vs_exact_control'] for x in rows)/2,
        mean_delta_vs_matched_parent=sum(x['residual_delta_vs_W07'] for x in rows)/2,
        outer_to_fit_error_ratio=sum(x['residual_outer_Time_MAE']/x['residual_fit_Time_MAE'] for x in rows)/2,
        fit_to_parent_error_ratio=sum(x['residual_fit_Time_MAE']/x['W07_outer_Time_MAE'] for x in rows)/2,
        parent_ratio_scope='Diagnostic fit versus matched-parent outer errors, NOT equivalent fit sets or a representation lower bound',
        matched_fit_comparison=False,
        recipe_hash=hashlib.sha256(json.dumps(dict(source=results[ids[0]]['source_hash'],config=dict(mechanism='residual')),sort_keys=True).encode()).hexdigest(),
        decision='reject_recipe',diagnostic_depth_evidence=True,
        root_reason='Real improvement of weak control in both folds, yet fit and outer7s remain well behind W07. Do not increase the same width/depth/seed; concentrate on common-excluded final-serving objective. Preserve child as function-bottleneck evidence.',
        rows=rows,result_bindings=bindings,local_only=True,all_development_rows_previously_reused=True,official_feedback_used=False,time=now())
    event['diagnosis']=diagnose(event)
    ledger=json.loads((ROOT/'REVIEW_LEDGER.json').read_text('utf-8'))
    if not any(e['event_id']==event['event_id'] for e in ledger):ledger.append(event)
    put(ROOT/'REVIEW_LEDGER.json',ledger);put(ROOT/'reviews/RESIDUAL_FUNCTION_ROOT_RESULT_REVIEW.json',event)
    put(ROOT/'POLICY_REPLAY.json',prefix_replay(ledger));put(ROOT/'reviewed_jobs.json',sorted(set(json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8')))|set(ids)))
    print(json.dumps(dict(status='reviewed_complete_family_no_candidate',diagnosis=event['diagnosis'],rows=rows),ensure_ascii=False))
if __name__=='__main__':main()
