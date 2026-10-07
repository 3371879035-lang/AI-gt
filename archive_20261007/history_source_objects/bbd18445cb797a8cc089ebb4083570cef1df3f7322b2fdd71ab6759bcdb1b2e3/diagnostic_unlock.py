"""Critic-generated revision: require a second feedback receipt before pruning.

It sacrifices some savings to keep one diagnostic continuation when cold early
points peak and dip within a single delivered receipt. This is a structural
change in feedback admission, not a seed/learning-rate search.
"""
from policy_api import MARGIN, retained_record, unobserved_or_cap, visible_best
from incumbent import decide as retained_incumbent


def decide(state, context):
    fixed = unobserved_or_cap(state)
    if fixed:
        return fixed
    base = retained_incumbent(state, context)
    if state['protocol']['initialization'] != 'cold' or state['completed_segments'] < 2:
        return base
    best = visible_best(state['points'])
    delivered_tails = [p for p in state['points'] if p.get('segment_terminal')]
    if (len(delivered_tails) >= 2 and all(
            p['step'] > best['step'] and p['score'] < best['score'] - MARGIN
            for p in delivered_tails[-2:])):
        return {'action': 'stop_retaining_incumbent', 'priority': 0.0,
                'reason': 'Two separate delivered segment tails remain below visible peak after one diagnostic unlock',
                'retained': retained_record(state), 'structural_branch_credit': True,
                'margin_is_calibrated_noise': False, 'convergence_proven': False}
    return base
