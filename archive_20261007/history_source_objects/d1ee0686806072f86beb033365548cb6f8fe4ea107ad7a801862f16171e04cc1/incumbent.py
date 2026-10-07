"""Retained actual harness code; the parent generation installed exact snapshots.

The numerical functions below are copied from both existing frozen policies.
The snapshots are loaded by the evolution runner only to provide a comparable
action interface. No legacy controller or training runner is imported.
"""
from policy_api import unobserved_or_cap, retained_record


def decide(state, context):
    fixed = unobserved_or_cap(state)
    if fixed:
        return fixed
    if state['protocol']['initialization'] == 'cold':
        from incumbent_energy_snapshot import priority
        result = priority(state['points'], state['seconds_per_update'])
        result['priority'] = result.get('acquisition', 0.0)
    else:
        from incumbent_saved_snapshot import select
        result = select(state['points'], state['points'][0]['score'],
                        state['seconds_per_update'], mode='baseline_anchor_guarded',
                        grace=state['protocol']['minimum_updates'],
                        rungs=state['protocol']['checkpoint_steps'])
        result['priority'] = result.get('acquisition_gain_per_second', 0.0)
    result['retained'] = retained_record(state)
    return result
