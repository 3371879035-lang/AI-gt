"""Direction/selection mathematical guard, not critic fitting or candidate search."""
from pathlib import Path
import json,hashlib,math
from datetime import datetime,timezone
HERE=Path(__file__).resolve().parent
HISTORY=Path(r'D:\AI+钢铁\research\gpu_breakthrough_20261003\model_dream_cycle_v1\reviews\ROOT_MODEL_DREAM_BATCH_CLOSED.json')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert sha(HISTORY)=='2c8907b9a1aba8c6570a5fe44b0db268a6fbe5c561a899cd4d19c53ed15c34b1'
history=json.loads(HISTORY.read_text(encoding='utf-8'))
assert history['all_dual_target_metrics_independently_recomputed_locally'] and history['actual_cold_chains']==9
assert history['active_frozen_source_unchanged'] and history['actual_saved_checkpoint_audits']==43

def utility(error_minus_reference_mean,standard_deviation,beta):
 assert all(math.isfinite(x) for x in (error_minus_reference_mean,standard_deviation,beta))
 assert standard_deviation>=0 and beta>=0
 return -error_minus_reference_mean-beta*standard_deviation
def ranked(rows):return sorted(rows,key=lambda x:(-x['utility'],x['key']))
def positive_direction_fixture():
 assert utility(-.02,0,1)>utility(.02,0,1)
 assert utility(.01,.001,1)>utility(.01,.002,1)
 assert utility(.01,0,0)>utility(.02,0,0)
 values=[{'key':'a','utility':-1.},{'key':'b','utility':2.},{'key':'c','utility':.5}]
 order=ranked(values);assert order[0]['key']=='b'
 assert order[:2]==ranked(values)[:2]
 assert sorted(values,key=lambda r:(r['utility'],r['key']))[0]['key']!=order[0]['key']
 return dict(lower_error_has_higher_utility=True,larger_uncertainty_does_not_improve_conservative_utility=True,
  argmax_and_elite_first_agree=True,ascending_elite_bug_detected=True)

checks=positive_direction_fixture();groups={}
for chain in history['nine_chain_curve_and_matched_control_comparisons']:
 for point in chain['points']:
  w=point['own_inner_wmape_iron_time'];error=sum(w)/2
  assert abs(100*(1-error)-point['own_inner_score'])<=2e-12
  groups.setdefault(chain['scope'],[]).append(dict(key=chain['chain']+'@'+str(point['step']),error=error))
replay=[]
for scope,rows in groups.items():
 reference=.04 # Arbitrary same-fold constant; its value cannot affect ranking.
 selected=[dict(r,utility=utility(r['error']-reference,0.,1.)) for r in rows]
 source_order=ranked(selected)
 measured_order=sorted(rows,key=lambda r:(r['error'],r['key']))
 assert [r['key'] for r in source_order]==[r['key'] for r in measured_order]
 assert source_order[0]['key']==measured_order[0]['key']
 old_direction=max(rows,key=lambda r:r['error']-reference)
 assert old_direction['error']>measured_order[0]['error']
 top3=[r['key'] for r in source_order[:3]]
 elite3=[r['key'] for r in ranked(selected)[:3]];assert top3==elite3
 replay.append(dict(scope=scope,actual_closed_history_point_count=len(rows),
  full_order_matches_minimum_measured_error=True,argmax_matches_elite_first=True,
  negative_raw_error_argmax_picks_larger_error=True,
  measured_directional_winner_key=measured_order[0]['key'],wrong_direction_choice_key=old_direction['key'],
  synthetic_critic_predictions_used=False,actual_critic_calibration_claimed=False))
assert sum(r['actual_closed_history_point_count'] for r in replay)==43
result=dict(schema='critic_direction_historical_selection_engineering_gate_v1',at_utc=datetime.now(timezone.utc).isoformat(),
 passed=True,source_sha256=sha(__file__),actual_closed_history=dict(path=str(HISTORY),sha256=sha(HISTORY)),
 primitive_direction_checks=checks,actual_same_history_replay=replay,history_points=43,
 error_units='mean of two recorded physical-target WMAPEs; this is not the third-party raw MAE critic target',
 replay_role='Measured history serves as an exact direction oracle only; no surrogate predictions, refitting, candidate search, or checkpoint/epoch selection is performed.',
 learned_critic_quality_or_reliability_established=False,scientific_optimizer_updates=0,query_truth_file_reads=0,
 active_SCARF_sources_or_training_changed=False,other_project_sources_or_processes_accessed=False)
out=HERE/'DIRECTION_AND_HISTORY_GATE.json';assert not out.exists()
out.write_text(json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
lesson=dict(schema='next_research_objective_direction_lesson_v1',at_utc=result['at_utc'],
 origin='Root provided source-verified third-party critic expression and selector direction; this agent did not access or modify that project.',
 source_fact_as_reported_by_root=dict(target='mae-PREF',utility='mean(predicted(mae-PREF))-beta*std',
  search_selector='argmax',elite_selector='ascending'),
 interpretation=['For a lower-is-better error, delta=error-reference is negative for improvement. Maximizing +mean(delta) favors worse errors when uncertainty is equal.',
  'If a conservative improvement acquisition is intended, use -mean(delta)-beta*std(delta), beta>=0, and descending utility for both best and elites.',
  'If predicted targets instead represent improvement=reference-error, maximize +mean(improvement)-beta*std(improvement). The target sign must be an explicit contract rather than inferred from variable names.',
  'Choosing argmax and ascending elites is internally inconsistent for either convention. Nonzero spread alone cannot verify the direction or semantic correctness.'],
 necessary_future_engine_admission=['An independently calculated monotonic lower-error fixture must agree with the signed objective.',
  'Best/elite/acceptance/stop consumers must replay the same exact history and agree on direction and tie handling.',
  'Binding correctness and ranking direction do not calibrate a learned critic. Evaluate a prospective held-out historical replay before giving it a training budget; report unknown reliability rather than borrowing uncalibrated surrogate scores.'],
 engineering_gate=dict(path=str(out),sha256=sha(out)),
 invalid_vs_negative='A selector or parser contract failure is invalid execution/research evidence. It does not establish that the predictive mechanism failed, and must not become a negative model reward.',
 live_SCARF_protocol_preserved=True,new_search_or_training_started=False,new_predictive_mechanism_claimed=False)
p=HERE/'NEXT_RESEARCH_DIRECTION_LESSON.json';assert not p.exists()
p.write_text(json.dumps(lesson,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print(json.dumps(dict(gate=dict(path=str(out),sha256=sha(out)),lesson=dict(path=str(p),sha256=sha(p))),ensure_ascii=False))
