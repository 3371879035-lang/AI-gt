"""Model-authored revision: stop spending after sustained visible drawdown.

This edit emerged from the completed discovery history. It preserves the saved
function guard for warm starts, protects a cold mechanism through its declared
minimum, retains each visible best state, and shifts abandoned continuation
credit into an explicit structural-branch request. It does not promise that the
observed drawdown is larger than independent training noise.
"""
from policy_api import MARGIN, retained_record, unobserved_or_cap, visible_best
from incumbent import decide as retained_incumbent


def decide(state, context):
    fixed = unobserved_or_cap(state)
    if fixed:
        return fixed
    base = retained_incumbent(state, context)
    if state['protocol']['initialization'] != 'cold':
        return base
    best = visible_best(state['points'])
    after_best = [p for p in state['points'] if p['step'] > best['step']]
    sustained = (len(after_best) >= 2 and
                 all(p['score'] < best['score'] - MARGIN for p in after_best[-2:]))
    if sustained:
        return {'action': 'stop_retaining_incumbent', 'priority': 0.0,
                'reason': 'After the declared minimum, two completed post-peak points lose at least .05 own-inner score',
                'retained': retained_record(state),
                'released_next_segment_updates': base.get('target', state['completed_updates']) - state['completed_updates'],
                'structural_branch_credit': True,
                'margin_is_calibrated_noise': False,
                'independent_training_noise_calibrated': False,
                'convergence_proven': False}
    base['reason'] = 'Minimum protected; no sustained visible drawdown, incumbent priority continues deepening'
    return base
