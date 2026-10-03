"""Own contracted review-tree replay; no training, data targets, or model weights.

Only the host reads bound review records. A restricted pure Python policy
receives a fresh JSON copy of visited feedback and eligible metadata. This
is executable source editing, not a finite recipe grammar or an RL trainer.
"""
import ast
import hashlib
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).resolve().parent
OLD = HERE.parent.parent / '20261003_until11'
ROOT = HERE.parent

def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()

def dump(name, value):
    path = HERE / name
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', 'utf-8')
    return sha(path)

def read(path):
    return json.loads(pathlib.Path(path).read_text('utf-8-sig'))

def construct():
    ledger = read(OLD / 'REVIEW_LEDGER.json')
    graph = read(OLD / 'RESEARCH_GRAPH.json')
    graph_map = {row['experiment_id']: row for row in graph}
    nodes = []
    previous_recipe = {}
    experiment_owner = {}
    for ordinal, row in enumerate(ledger):
        ident = row['review_id']
        jobs = row.get('job_ids', [])
        experiment_ids = [job.rsplit('_dev', 1)[0] for job in jobs]
        entries = [graph_map[k] for k in experiment_ids if k in graph_map]
        declared_parents = list(dict.fromkeys(e.get('research_parent', '') for e in entries))
        recipe = row.get('recipe_hash')
        parent = 'root'
        topology = 'root: unresolved or textual historical parent'
        if recipe in previous_recipe:
            parent = previous_recipe[recipe]
            topology = 'same recipe sequential aggregate review, not new fitted generation'
        else:
            for declared in declared_parents:
                if declared in experiment_owner:
                    parent = experiment_owner[declared]
                    topology = 'RESEARCH_GRAPH exact experiment research_parent'
                    break
                if declared.startswith('B14 '):
                    hit = [n for n in nodes if n['meta']['family'] == 'physical_LAD_profiled_CP_body']
                    if hit:
                        parent = hit[-1]['id']; topology = 'RESEARCH_GRAPH B14 textual lineage resolved to completed review'
                if declared.startswith('B12 '):
                    hit = [n for n in nodes if n['meta']['family'] == 'complete_teacher_world_serving_boundary']
                    if hit:
                        parent = hit[-1]['id']; topology = 'RESEARCH_GRAPH B12 textual lineage resolved to completed review'
        depth = 1 + next((n['meta']['depth'] for n in nodes if n['id'] == parent), 0)
        declared_cost = sum({e['experiment_id']: e.get('estimated_seconds', 180) for e in entries}.values()) or 180
        valid = row.get('valid_evidence', False)
        feedback = {'valid': valid, 'verdict': row.get('decision', 'unknown'),
                    'parent_delta': row.get('delta_vs_matched_parent'),
                    'control_delta': row.get('delta_vs_mechanism_control'),
                    'diagnosis': row.get('causal_diagnosis', ''),
                    'recorded_seconds': row.get('seconds'),
                    'recipe_hash': recipe, 'source_hash': row.get('source_hash')}
        meta = {'id': ident, 'parent': parent, 'family': row.get('family', 'unclassified'),
                'depth': depth, 'ordinal': ordinal, 'declared_attempt_cost': declared_cost,
                'hypotheses': list(dict.fromkeys(e.get('hypothesis', '') for e in entries)),
                'source_hashes': list(dict.fromkeys(e.get('source_hash', '') for e in entries)),
                'topology_binding': topology, 'declared_parent_text': declared_parents}
        nodes.append({'id': ident, 'meta': meta, 'feedback': feedback})
        if recipe:
            previous_recipe[recipe] = ident
        for experiment in experiment_ids:
            experiment_owner[experiment] = ident
    # New root feedback is established history, not hidden future evidence.
    reset = read(ROOT / 'REVIEW_LEDGER.json')
    prefix = []
    for row in reset:
        prefix.append({'id': row.get('event_id', 'reset'), 'family': row.get('family'),
                       'feedback': {'valid': row.get('evidence_valid', False),
                                    'parent_delta': row.get('mean_delta_vs_matched_parent'),
                                    'control_delta': row.get('mean_delta_vs_exact_control'),
                                    'verdict': row.get('decision'), 'diagnosis': row.get('diagnosis'),
                                    'source_hash': row.get('result_bindings', [{}])[0].get('source_hash')}})
    nodes.append({'id': 'unobserved_new_service_objective',
                  'meta': {'id': 'unobserved_new_service_objective', 'parent': 'held_world_physical_head_two_fold',
                           'family': 'common_excluded_final_serving_risk', 'depth': 9,
                           'ordinal': 27, 'declared_attempt_cost': 180,
                           'hypotheses': ['Joint final-serving-risk supervision with shared C exclusion'],
                           'source_hashes': [], 'topology_binding': 'new root proposal; unknown replay outcome'},
                  'feedback': None})
    # Outcomes embedded in historical filenames (e.g. *_stop) must not leak
    # into eligible metadata. Public identifiers are opaque stable ordinals.
    public_ids = {n['id']: 'node_' + str(i).zfill(3) for i,n in enumerate(nodes)}
    for node in nodes:
        original = node['id']
        node['historical_review_id'] = original
        node['id'] = public_ids[original]
        node['meta']['id'] = node['id']
        node['meta']['parent'] = public_ids.get(node['meta']['parent'], 'root')
    bindings = [{'path': str(p), 'sha256': sha(p)} for p in
                (OLD/'REVIEW_LEDGER.json', OLD/'RESEARCH_GRAPH.json', ROOT/'REVIEW_LEDGER.json',
                 ROOT/'cloud_history_audit'/'INDEPENDENT_HISTORY_MECHANISM_AUDIT.json')]
    tree = {'format': 'contracted_aggregate_review_tree_v1', 'nodes': nodes, 'initial_prefix': prefix,
            'input_bindings': bindings, 'cost_contract': 'Each review reveal counts one attempt. Actual seconds may aggregate overlapping fit reports and are descriptive only.',
            'topology_contract': 'Contracted review tree reconstructed from exact research_parent and sequential recipe reviews. Unresolved historical parents attach root; not original filesystem/generation Dream-RSI world.'}
    dump('world.json', tree)
    return tree

def load_policy(path):
    source = path.read_text('utf-8')
    tree = ast.parse(source)
    denied = (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal, ast.With, ast.AsyncWith,
              ast.ClassDef, ast.Try, ast.Raise, ast.Delete, ast.While, ast.Await, ast.Yield)
    forbidden = {'open', 'exec', 'eval', 'compile', 'getattr', 'setattr', 'vars', 'globals',
                 'locals', 'input', '__import__', 'breakpoint', 'help', 'dir', 'type', 'object',
                 'file', 'network', 'officialscore', 'y'}
    for node in ast.walk(tree):
        if isinstance(node, denied):
            raise ValueError('policy capability denied: ' + type(node).__name__)
        if isinstance(node, ast.Name) and (node.id in forbidden or node.id.startswith('__')):
            raise ValueError('policy name denied: ' + node.id)
        if isinstance(node, ast.Attribute) and node.attr != 'get':
            raise ValueError('policy attribute denied: ' + node.attr)
    namespace = {'__builtins__': {k: v for k,v in {'sorted': sorted, 'sum': sum, 'len': len,
                  'min': min, 'max': max, 'int': int, 'float': float, 'bool': bool,
                  'any': any, 'all': all, 'set': set, 'range': range, 'abs': abs}.items()}}
    exec(compile(tree, str(path), 'exec'), namespace)
    return namespace['decide']

def invoke(policy, observation):
    copied = json.loads(json.dumps(observation))
    counter = [0]
    def trace(frame, event, arg):
        counter[0] += 1
        if counter[0] > 100000:
            raise RuntimeError('pure policy instruction cap')
        return trace
    prior = sys.gettrace()
    sys.settrace(trace)
    try:
        result = policy(copied)
    finally:
        sys.settrace(prior)
    return json.loads(json.dumps(result))

def replay(policy_file, tree, budget=12):
    policy_path = HERE/policy_file
    policy = load_policy(policy_path)
    visited = {'root'}
    prefix = list(tree['initial_prefix'])
    trace = []
    stopped = 'budget'
    for step in range(budget):
        eligible = [n['meta'] for n in tree['nodes'] if n['id'] not in visited and n['meta']['parent'] in visited]
        observation = {'prefix': prefix, 'eligible': eligible, 'remaining_attempts': budget-step}
        input_hash = hashlib.sha256(json.dumps(observation, sort_keys=True).encode()).hexdigest()
        action = invoke(policy, observation)
        if action.get('stop'):
            trace.append({'step': step, 'observation': observation, 'input_sha256': input_hash, 'action': action})
            stopped = 'policy'; break
        selected = action['select']
        ids = {n['id'] for n in eligible}
        if not selected or len(selected) != len(set(selected)) or not set(selected)<=ids:
            raise ValueError('eligible policy action contract')
        if len(selected)>budget-step:
            raise ValueError('attempt budget')
        # Current implementation exposes one sequential reveal per round.
        if len(selected)!=1:
            raise ValueError('pilot W=1 sequential interface')
        node = next(n for n in tree['nodes'] if n['id']==selected[0])
        feedback = node['feedback']
        trace.append({'step': step, 'observation': observation, 'input_sha256': input_hash,
                      'action': action, 'revealed': feedback})
        visited.add(node['id'])
        if feedback is None:
            stopped = 'unknown_unscored_boundary'; break
        prefix = prefix + [{'id': node['id'], 'family': node['meta']['family'], 'feedback': feedback}]
    revealed = [t for t in trace if t.get('revealed') is not None]
    measured = [t for t in revealed if t['revealed']['valid']]
    deltas = [t['revealed']['parent_delta'] for t in measured if t['revealed']['parent_delta'] is not None]
    result = {'policy': policy_file, 'policy_sha256': sha(policy_path), 'world_sha256': sha(HERE/'world.json'),
              'attempt_cap': budget, 'attempts': len(revealed), 'termination': stopped,
              'known_valid_families': len({next(n['meta']['family'] for n in tree['nodes'] if n['id']==t['action']['select'][0]) for t in measured}),
              'best_parent_delta': max(deltas) if deltas else None, 'positive_parent_gain_found': any(d>1e-6 for d in deltas),
              'quality_claim': 'historical replay only; no future-score or generalization claim',
              'trace': trace}
    dump(policy_path.stem+'_replay.json', result)
    return result

if __name__ == '__main__':
    tree = construct() if '--construct' in sys.argv else read(HERE/'world.json')
    policies = [v for v in sys.argv[1:] if v.endswith('.py')]
    for policy in policies:
        result = replay(policy, tree)
        print(json.dumps({k:v for k,v in result.items() if k!='trace'}, ensure_ascii=False))
