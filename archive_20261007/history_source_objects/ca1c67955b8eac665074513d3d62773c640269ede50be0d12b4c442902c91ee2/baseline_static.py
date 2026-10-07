"""Static breadth-first same-attempt-budget comparator."""
def decide(observation):
    eligible = observation['eligible']
    if not eligible or observation['remaining_attempts'] == 0:
        return {'select': [], 'stop': True, 'reason': 'exhausted'}
    node = sorted(eligible, key=lambda n: (n['depth'], n['ordinal']))[0]
    return {'select': [node['id']], 'stop': False, 'reason': 'static breadth-first creation order'}
