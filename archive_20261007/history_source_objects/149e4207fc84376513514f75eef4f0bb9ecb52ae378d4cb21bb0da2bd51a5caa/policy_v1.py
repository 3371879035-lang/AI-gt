"""Model rewrite after v0 replay: distinguish useful diagnosis from a winner.

v0 spent budget on cheap unbound engineering records and kept following
weak-control gain despite substantial strong-parent deficits. This rewrite
requests bounded breadth, completes informative confirmations, and stops
revisiting rejected source lineages without a changed component boundary.
"""
def decide(observation):
    prefix = observation['prefix']
    frontier = observation['eligible']
    evidence = {row['id']: row['feedback'] for row in prefix}
    measured = [row for row in prefix if row['feedback'].get('valid')]
    families = set(row['family'] for row in measured)
    historical = [row for row in measured if row['id'] != 'RESET_B01_complete_family']
    parent_gains = [row['feedback'].get('parent_delta') for row in historical]
    positive = any(gain is not None and gain > 0.000001 for gain in parent_gains)
    # A bounded falsification pass is evidence, not an instruction to keep
    # searching the same finite negative tree until its weakest loss looks good.
    if len(set(row['family'] for row in historical)) >= 8 and not positive:
        return {'select': [], 'stop': True,
                'reason': 'Eight measured mechanisms without strong-parent gain; reserve remaining budget for unknown structural change'}
    supported = [node for node in frontier if node.get('source_hashes') and node.get('hypotheses')]
    if not supported or observation['remaining_attempts'] == 0:
        return {'select': [], 'stop': True, 'reason': 'no source-bound eligible candidate or no budget'}
    def rank(node):
        parent = evidence.get(node['parent'], {})
        fresh = node['family'] not in families
        falsified_same_family = (parent.get('verdict') == 'reject_recipe' and
                                 any(row['id'] == node['parent'] and row['family'] == node['family'] for row in prefix))
        return (int(not falsified_same_family), int(fresh),
                int(parent.get('verdict') == 'mechanism_depth'),
                -node['depth'], -node['ordinal'])
    ordered = sorted(supported, key=rank, reverse=True)
    return {'select': [ordered[0]['id']], 'stop': False,
            'reason': 'Source-bound breadth; then informative mechanism confirmation; defer repeated falsified lineage'}
