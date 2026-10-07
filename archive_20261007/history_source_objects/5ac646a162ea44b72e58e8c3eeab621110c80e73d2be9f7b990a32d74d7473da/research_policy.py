"""Evidence gates, not an autonomous hypothesis-generating model."""
import math

def diagnose(e):
    required = {'event_id','problem_id','expected_folds','completed_folds','evidence_valid'}
    if not required <= e.keys(): raise ValueError('Incomplete causal event schema')
    if set(e['completed_folds']) != set(e['expected_folds']): return 'pending'
    if not e['evidence_valid']: return 'invalid_engineering'
    if not e.get('deployed_prediction_moves',True): return 'inert'
    if not e.get('training_matches_serving',True): return 'objective_mismatch'
    if e.get('matched_fit_comparison',False) and e.get('fit_to_parent_error_ratio',0)>1.5 and e.get('outer_to_fit_error_ratio',math.inf)<1.3:
        return 'representation_insufficient'
    if e.get('outer_to_fit_error_ratio',0)>2 and e.get('fit_improved',False): return 'generalization_gap'
    if e.get('mean_delta_vs_matched_parent',0)>0: return 'local_confirmation_needed'
    if e.get('mechanism_changed',False) and e.get('mean_delta_vs_exact_control',0)>0:
        return 'active_but_weak_requires_new_causal_child'
    return 'recipe_rejected'

def eligible(proposal, events):
    if not proposal.get('root_reviewed_source_tests_and_smoke'): return False
    if not proposal.get('exact_control'): return False
    if not proposal.get('one_causal_change'): return False
    if proposal.get('official_feedback_for_fit',False): return False
    rejected={e['recipe_hash'] for e in events if 'recipe_hash' in e and
              diagnose(e) not in ('pending','invalid_engineering') and
              (diagnose(e)=='recipe_rejected' or e.get('decision')=='reject_recipe')}
    if proposal['recipe_hash'] in rejected: return False
    if proposal.get('repeat_seed_or_parameter_only',False): return False
    return True

def continuation(row, grace_steps, min_gain=.0001, stale_patience=2):
    """No adjacent-decline conjunction. Use only currently observed inner data.

    CI here is conditional on reused development rows, not independent seed
    uncertainty. This rule is a budget heuristic, not a convergence certificate.
    """
    done=int(row['completed_steps'])
    if not row.get('evidence_valid',True): return 'repair_engineering'
    if done<grace_steps: return 'minimum_observation'
    best=row.get('last_vs_prior_incumbent')
    if best is not None and float(best['upper']) < -min_gain: return 'stop_below_best'
    if int(row.get('checks_without_new_best',0))>=stale_patience: return 'stop_stagnant'
    if best is None and int(row.get('missing_diagnostic_checks',0))>=1: return 'stop_missing_evidence'
    return 'one_bounded_observation'

def prefix_replay(events):
    """Every decision sees exactly the already-observed event prefix."""
    history=[];out=[]
    for event in events:
        out.append(dict(event_id=event['event_id'],prior_events=[x['event_id'] for x in history],
                        diagnosis=diagnose(event),not_counterfactual_policy_evaluation=True))
        history.append(event)
    return out

def capacity(available_gib,used_cpu_cores,logical_cores,future_reserved_gib,worker_gib,
             memory_reserve=5.,cpu_reserve=2.):
    if worker_gib<=0: raise ValueError('Worker memory estimate must be positive')
    return max(0,min(math.floor((available_gib-future_reserved_gib-memory_reserve)/worker_gib),
                     math.floor(logical_cores-used_cpu_cores-cpu_reserve)))
