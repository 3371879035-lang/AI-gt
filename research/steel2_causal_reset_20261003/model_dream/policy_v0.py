"""Model proposal 0: follow active mechanisms before widening search."""
def decide(observation):
    prefix = observation['prefix']
    frontier = observation['eligible']
    if not frontier or observation['remaining_attempts'] == 0:
        return {'select': [], 'stop': True, 'reason': 'frontier/budget exhausted'}
    evidence = {row['id']: row['feedback'] for row in prefix}
    def value(node):
        parent = evidence.get(node['parent'], {})
        active = parent.get('control_delta')
        near = parent.get('parent_delta')
        return (int(active is not None and active > 0),
                int(near is not None and near > -0.05),
                node['depth'], -node['declared_attempt_cost'], -node['ordinal'])
    ordered = sorted(frontier, key=value, reverse=True)
    return {'select': [ordered[0]['id']], 'stop': False,
            'reason': 'Follow measured control improvement; then near-parent lineage; then depth'}
