"""One complete paired-fold causal event, with no row-level publishing."""
from pathlib import Path
import sys,json,hashlib
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import sha,read,put,now
from research_policy import prefix_replay
ids=[f'DREAM_P3_{arm}_dev{fold}' for arm in ('Additive','Product') for fold in (0,1)]
results={i:read(ROOT/'results'/(i+'.json')) for i in ids}
assert all(r and r['status']=='completed' and r['seed']==2026100301 and not r['outer_labels_used_for_selection'] for r in results.values())
rows=[];bindings=[]
for fold in ('dev0','dev1'):
    a=results['DREAM_P3_Additive_'+fold];p=results['DREAM_P3_Product_'+fold]
    assert a['parent_recipe_hash']==p['parent_recipe_hash'] and a['source_hash']==p['source_hash']
    record={'fold':fold,'product_delta_vs_W07':p['score_delta_vs_same_local_parent'],
      'additive_delta_vs_W07':a['score_delta_vs_same_local_parent'],
      'product_delta_vs_additive':p['metrics']['score']-a['metrics']['score']}
    for arm,r in [('additive',a),('product',p)]:
        curve=read(r['curves_path']);selected=r['selected_settings']['epochs']
        assert len(curve['refit'])==selected+1 and curve['selection'][selected]['epoch']==selected
        assert curve['selection'][selected]['selection_time_mae']==min(x['selection_time_mae'] for x in curve['selection'])
        record[arm]={'selected_epoch':selected,'selection_steps':len(curve['selection'])-1,
          'initial_fit_mae_min':curve['selection'][0]['fit_time_mae'],
          'last_fit_mae_min':curve['selection'][-1]['fit_time_mae'],
          'initial_inner_mae_min':curve['selection'][0]['selection_time_mae'],
          'selected_inner_mae_min':curve['selection'][selected]['selection_time_mae'],
          'last_inner_mae_min':curve['selection'][-1]['selection_time_mae'],
          'outer_mae_min':r['metrics']['mae'][1],'parent_outer_mae_min':r['parent_metrics']['mae'][1]}
    rows.append(record)
for i,r in results.items():
    j=read(ROOT/'jobs'/(i+'.json'));assert sha(Path(j['source_directory'])/j['module'])==j['source_files'][j['module']]
    assert sha(r['model_path'])==r['model_sha256']
    bindings.append(dict(job=i,result_sha256=sha(ROOT/'results'/(i+'.json')),curve_sha256=sha(Path(r['curves_path'])),source_hash=r['source_hash']))
event=dict(event_id='MODEL_POWER_ALGEBRA_complete_family',family='MODEL_DREAM_P3_NONINTEGER_POWER_ALGEBRA',
  problem_id='P2',expected_folds=['dev0','dev1'],completed_folds=['dev0','dev1'],
  evidence_valid=True,metric_scope='local_outer_matched_parent',training_matches_serving=True,
  decision='reject_recipe',diagnosis='Inner early gain did not transfer on dev0; dev1 selected exact zero. Product interaction does not provide useful control-relative effect.',
  root_reason='Both stages executed; selection fit risk decreased while later inner worsened. Not inert, not short-run failure. No seed/lr/rank/epoch repeat. Does not establish noise floor or all interaction models impossible.',
  mean_delta_vs_exact_control=sum(x['product_delta_vs_additive'] for x in rows)/2,
  mean_delta_vs_matched_parent=sum(x['product_delta_vs_W07'] for x in rows)/2,
  rejected_module_sha256=read(ROOT/'jobs'/('DREAM_P3_Product_dev0.json'))['source_files']['power_algebra.py'],
  rejected_configs=[{'arm':'product'},{'arm':'additive'}],
  recipe_hash=hashlib.sha256(json.dumps(dict(source=results[ids[0]]['source_hash'],config={'arm':'product'}),sort_keys=True).encode()).hexdigest(),
  rows=rows,result_bindings=bindings,local_only=True,all_development_rows_previously_reused=True,
  dev0_engineering_replay_not_independent=True,official_feedback_used=False,time=now())
ledger=read(ROOT/'REVIEW_LEDGER.json',[])
assert not any(e['event_id']==event['event_id'] for e in ledger)
ledger.append(event);put(ROOT/'REVIEW_LEDGER.json',ledger)
put(ROOT/'reviews/POWER_ALGEBRA_ROOT_RESULT_REVIEW.json',event)
put(ROOT/'POLICY_REPLAY.json',prefix_replay(ledger))
put(ROOT/'reviewed_jobs.json',sorted(set(read(ROOT/'reviewed_jobs.json',[]))|set(ids)))
print(json.dumps({'status':'root_reviewed_complete_family_no_candidate','rows':rows},ensure_ascii=False))
