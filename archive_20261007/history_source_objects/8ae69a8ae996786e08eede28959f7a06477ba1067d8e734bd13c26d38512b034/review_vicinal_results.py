"""Complete paired family review after root read of actual source and curves."""
from pathlib import Path
import sys,json,hashlib,math
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
from research_policy import prefix_replay
ids=[f'DREAM_P4_{arm}_dev{fold}' for arm in ('Endpoint','Midpoint') for fold in (0,1)]
results={i:read(ROOT/'results'/(i+'.json')) for i in ids}
assert all(r and r['status']=='completed' and r['seed']==2026100301 and not r['outer_labels_used_for_selection'] for r in results.values())
rows=[];bindings=[]
for fold in ('dev0','dev1'):
    end=results['DREAM_P4_Endpoint_'+fold];mid=results['DREAM_P4_Midpoint_'+fold]
    assert end['parent_recipe_hash']==mid['parent_recipe_hash'] and end['source_hash']==mid['source_hash']
    row=dict(fold=fold,endpoint_delta_vs_W07=end['score_delta_vs_same_local_parent'],
        midpoint_delta_vs_W07=mid['score_delta_vs_same_local_parent'],
        midpoint_delta_vs_endpoint=mid['metrics']['score']-end['metrics']['score'])
    for arm,r in [('endpoint',end),('midpoint',mid)]:
        curve=read(r['curves_path']);epoch=r['selected_settings']['epochs']
        assert len(curve['refit'])==epoch+1
        chosen=next(x for x in curve['selection'] if x['epoch']==epoch)
        assert math.isclose(chosen['selection_time_mae_min'],min(x['selection_time_mae_min'] for x in curve['selection']),abs_tol=1e-10)
        cold=read(ROOT/'artifacts'/r['job_id']/'FRESH_COLD_REPLAY.json')
        assert cold['fresh_process_bitwise'] and cold['Iron_bitwise_matched_parent'] and not cold['labels_accessed']
        assert cold['model_sha256']==r['model_sha256']
        row[arm]=dict(selected_epoch=epoch,selection_steps=len(curve['selection'])-1,
            initial_fit_mae_min=curve['selection'][0]['fit_time_mae_min'],last_fit_mae_min=curve['selection'][-1]['fit_time_mae_min'],
            initial_inner_mae_min=curve['selection'][0]['selection_time_mae_min'],selected_inner_mae_min=chosen['selection_time_mae_min'],
            last_inner_mae_min=curve['selection'][-1]['selection_time_mae_min'],outer_mae_min=r['metrics']['mae'][1],parent_outer_mae_min=r['parent_metrics']['mae'][1],
            fresh_cold_bitwise=True,Iron_exact=True)
    rows.append(row)
for i,r in results.items():
    j=read(ROOT/'jobs'/(i+'.json'))
    for n,h in j['source_files'].items():assert sha(Path(j['source_directory'])/n)==h
    for key in ('source_hash','seed','dataset_sha256','protocol_sha256','parent_recipe_hash'):assert j[key]==r[key]
    assert sha(r['model_path'])==r['model_sha256']
    bindings.append(dict(job=i,result_sha256=sha(ROOT/'results'/(i+'.json')),curve_sha256=sha(r['curves_path']),
        fresh_replay_sha256=sha(ROOT/'artifacts'/i/'FRESH_COLD_REPLAY.json'),source_hash=r['source_hash']))
passed=all(row['midpoint']['outer_mae_min']<row['endpoint']['outer_mae_min'] and row['midpoint']['outer_mae_min']<row['midpoint']['parent_outer_mae_min'] for row in rows)
assert not passed
event=dict(event_id='MODEL_VICINAL_complete_family',family='MODEL_DREAM_P4_LOCAL_RESIDUAL_VICINAL_CONSISTENCY',problem_id='P2',
    expected_folds=['dev0','dev1'],completed_folds=['dev0','dev1'],complete_family=True,evidence_valid=True,
    metric_scope='local_outer_matched_parent',training_matches_serving=True,
    primary_empirical_risk_matches_physical_serving=True,training_loss_is_pure_serving_risk=False,
    training_objective_explanation='Real endpoint serving L1 plus explicitly declared auxiliary midpoint residual regularization; no observed physical truth at virtual points.',
    decision='reject_recipe',
    diagnosis='Midpoint improves dev0 outer slightly, but dev1 selects epoch0 and ties both W07 and endpoint. Fails model-authored requirement of beating both on both folds.',
    root_reason='Engineering adverse inner contrast was not a universal outer failure: dev0 transfer sign reversed, now recorded. Fixed recipe stops after one complete comparison, not a fifth nuisance setting. No noise-floor inference.',
    mean_delta_vs_exact_control=sum(x['midpoint_delta_vs_endpoint'] for x in rows)/2,
    mean_delta_vs_matched_parent=sum(x['midpoint_delta_vs_W07'] for x in rows)/2,
    rejected_module_sha256=read(ROOT/'jobs/DREAM_P4_Midpoint_dev0.json')['source_files']['local_vicinal.py'],
    rejected_configs=[{'arm':'midpoint'},{'arm':'endpoint'}],
    recipe_hash=hashlib.sha256(json.dumps(dict(source=results['DREAM_P4_Midpoint_dev0']['source_hash'],config={'arm':'midpoint'}),sort_keys=True).encode()).hexdigest(),
    model_decision_sha256=sha(ROOT/'model_dream/after_vicinal_feedback/DECISION.json'),
    rows=rows,result_bindings=bindings,local_only=True,official_feedback_used=False,
    all_development_rows_previously_reused=True,dev0_engineering_replay_not_independent=True,
    candidate=False,large_gain_established=False,time=now())
ledger=read(ROOT/'REVIEW_LEDGER.json',[])
assert not any(e['event_id']==event['event_id'] for e in ledger)
ledger.append(event);put(ROOT/'REVIEW_LEDGER.json',ledger)
put(ROOT/'reviews/VICINAL_ROOT_RESULT_REVIEW.json',event)
put(ROOT/'POLICY_REPLAY.json',prefix_replay(ledger))
put(ROOT/'reviewed_jobs.json',sorted(set(read(ROOT/'reviewed_jobs.json',[]))|set(ids)))
print(json.dumps(dict(status='root_complete_fixed_family_reviewed_no_candidate',rows=rows),ensure_ascii=False))
