"""The policy boundary contains completed aggregate feedback only.

This module deliberately has no file, process, network or training operation.
Any future metric, final best field, receipt service duration for an unstarted
segment, or unknown branch score is outside this boundary.
"""
import copy
import math

MARGIN = 0.05  # Administrative materiality rule, NOT a calibrated noise bound.
SUPPORTED_PROTOCOLS = [
    {'initialization': 'cold', 'minimum_updates': 6000,
     'segment_targets': [6000, 12000, 20000],
     'checkpoint_steps': [0, 500, 2000, 6000, 12000, 20000]},
    {'initialization': 'saved_function', 'minimum_updates': 2000,
     'segment_targets': [2000, 4000, 6000],
     'checkpoint_steps': [0, 500, 1000, 2000, 4000, 6000]}]


def next_target(state):
    current = state['completed_updates']
    return next((s for s in state['protocol']['segment_targets'] if s > current), None)


def visible_best(points):
    return max(points, key=lambda p: (p['score'], -p['step'])) if points else None


def retained_record(state):
    best = visible_best(state['points'])
    if best is None:
        return None
    return {'step': best['step'], 'score': best['score'],
            'checkpoint_reference': best.get('checkpoint_reference'),
            'checkpoint_sha256': best.get('checkpoint_sha256'),
            'receipt_sha256': best.get('receipt_sha256')}


def validate_visible_state(state):
    allowed = {'name', 'scope', 'arm', 'points', 'completed_updates',
               'completed_segments', 'seconds_per_update', 'protocol', 'status'}
    assert set(state) <= allowed, 'Policy view contains an undeclared field'
    assert state['protocol']['initialization'] in ['cold', 'saved_function']
    assert state['completed_updates'] >= 0
    points = state['points']
    assert [p['step'] for p in points] == sorted({p['step'] for p in points})
    for p in points:
        assert p['step'] <= state['completed_updates'], 'Future point leaked'
        assert math.isfinite(p['score'])
        assert not any(k in p for k in ['future_score', 'best_completed_step', 'final_best'])
    if points:
        assert points[-1]['step'] == state['completed_updates']
    return copy.deepcopy(state)


def unobserved_or_cap(state):
    validate_visible_state(state)
    target = next_target(state)
    if target is None:
        return {'action': 'administrative_cap', 'reason': 'Declared cap completed; no convergence claim',
                'retained': retained_record(state), 'priority': 0.0}
    if not state['points']:
        return {'action': 'continue', 'target': state['protocol']['minimum_updates'],
                'priority': 1e20, 'reason': 'Unobserved mechanism gets its freeze-declared minimum',
                'retained': None, 'score_estimate': None}
    if state['completed_updates'] < state['protocol']['minimum_updates']:
        return {'action': 'continue', 'target': state['protocol']['minimum_updates'],
                'priority': 1e20, 'reason': 'Complete minimum declared before feedback',
                'retained': retained_record(state)}
    return None


def branch_request(states):
    """A live source-edit request, deliberately unsupported in offline replay."""
    complete = [s for s in states if s['points']]
    if not complete or any(s['status'] in ['queued', 'running'] for s in states):
        return None
    return {'action': 'create_structural_branch',
            'score': None, 'cost': None, 'replay_support': 'unsupported_unobserved_branch',
            'reason': 'Known frontier has no admitted continuation; request a history-conditioned source edit',
            'source_edit_contract': {
                'parent': 'retained visible incumbent checkpoint and frozen source',
                'component_change_required': 'one identifiable model, objective, inference, or harness mechanism',
                'exclude': ['seed-only change', 'learning-rate-only sweep', 'external pretrained weights'],
                'critic_before_new_freeze': True,
                'real_own_inner_feedback_required_before_reward': True,
                'reserved_budget_is_not_a_predicted_score': True}}
