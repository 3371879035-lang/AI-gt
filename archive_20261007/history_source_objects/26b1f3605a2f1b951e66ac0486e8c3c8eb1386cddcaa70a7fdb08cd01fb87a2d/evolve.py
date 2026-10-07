"""Execute local, completed-own-inner discovery-tree policy evolution.

Run only with D:\\python\\python.exe -X utf8 -B. No GPU, remote, paid API,
training, prediction arrays, checkpoints, query truth or external model is used.
The evaluator knows observed receipts; policy call views know only delivered
prefixes. Replay cannot evaluate a source edit or continuation never observed.
"""
import ast
import copy
import hashlib
import heapq
import importlib.util
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
STUDY = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'policies'))
from policy_api import branch_request, retained_record, validate_visible_state, SUPPORTED_PROTOCOLS
from feedback_contract import validate_completed_receipt

READS = []
SOURCE_BINDINGS = []
POLICIES = ['incumbent', 'retained_frontier', 'diagnostic_unlock']
SAM_FREEZE = WORKSPACE / 'research/gpu_next_structure_scout_20261003/cold_sam_v1/FREEZE.json'
SAM_SHA = 'c75447cb960fb4c7954c4706a2543ebc47148aa4b8ec79ed11b2469bcc095b11'
FORBIDDEN_PARTS = {'metric_only', 'test', 'outer', '钢铁1', '钢铁2', 'dream-rsi-2'}


def sha_bytes(value):
    return hashlib.sha256(value).hexdigest()


def digest(value):
    return sha_bytes(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode('utf-8'))


def read_text(path):
    path = Path(path).resolve()
    assert path.is_relative_to(WORKSPACE), 'Read escaped authorized workspace'
    assert not FORBIDDEN_PARTS.intersection(p.lower() for p in path.parts)
    assert path.suffix in ['.json', '.py'], 'Only aggregate JSON and source text can be read'
    data = path.read_bytes()
    record = {'path': str(path), 'sha256': sha_bytes(data), 'bytes': len(data)}
    READS.append(record)
    return data.decode('utf-8-sig')


def read_json(path):
    return json.loads(read_text(path))


def write_json(name, obj):
    p = HERE / name
    assert p.resolve().is_relative_to(HERE)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    return sha_bytes(p.read_bytes())


def policy_load(name):
    path = HERE / 'policies' / (name + '.py')
    spec = importlib.util.spec_from_file_location('evolved_' + name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.decide


def make_history(batch, folder, initialization, minimum, targets, close_path):
    completed = read_json(folder / 'COMPLETED.json')
    freeze = read_json(folder / 'FREEZE.json')
    decisions = read_json(folder / 'POLICY_DECISIONS.json')
    closure = read_json(close_path)
    assert completed['active_workers'] == 0
    controller = folder / ('controller.py' if initialization == 'cold' else 'driver.py')
    read_text(controller)
    policy_path = folder / 'source/policy.py'
    policy_source = read_text(policy_path)
    policy_sha = sha_bytes(policy_source.encode('utf-8'))
    assert policy_sha == (freeze['policy_sha256'] if initialization == 'cold' else freeze['source_hashes']['policy.py'])
    snapshot = HERE / ('incumbent_energy_snapshot.py' if initialization == 'cold' else 'incumbent_saved_snapshot.py')
    snapshot.write_bytes(policy_source.encode('utf-8'))
    SOURCE_BINDINGS.append({'path': str(policy_path), 'sha256': policy_sha, 'snapshot': str(snapshot)})
    packet_info = {p['scope']: p for p in freeze['packets']}
    reviewed = {(v['scope'], v['arm']): v['curves'] for v in closure.get('nine_complete_curves', [])}
    chains = {}
    bound_receipts = []
    for name, chain in sorted(completed['chains'].items()):
        scope = chain['scope']
        assert scope in {'repeat_f0_inner', 'repeat_f1_inner', 'repeat_f2_inner'}
        arm = chain.get('arm', chain.get('risk'))
        assert arm
        points = {p['step']: p for p in chain['points']}
        if reviewed:
            rpoints = {p['step']: p for p in reviewed[(scope, arm)]}
            assert set(points) == set(rpoints)
            assert all(abs(p['score'] - rpoints[s]['own_inner_local_score']) < 1e-10 for s, p in points.items())
        files = sorted((folder / 'results').glob(name + '__to*/RESULT.json'),
                       key=lambda p: int(p.parent.name.rsplit('__to', 1)[1]))
        assert files, 'No completed receipt; cannot replay'
        prev = 0
        segments = []
        for receipt_path in files:
            receipt = read_json(receipt_path)
            receipt_sha = READS[-1]['sha256']
            target = int(receipt['completed_steps'])
            assert target in targets and target > prev
            assert receipt.get('initial_steps', prev) == prev
            assert receipt['source_hashes'] == freeze['source_hashes']
            assert receipt['query_truth_physically_absent'] is True
            if initialization == 'cold':
                matches = [d for d in decisions if d.get('completed_result_sha256') == receipt_sha]
                assert len(matches) == 1 and matches[0]['chain'] == name
            else:
                assert any(d['chain'] == name and d['actual_completed_result'] == receipt['id'] for d in decisions)
            duration = float(receipt['elapsed_seconds'])
            assert duration > 0 and math.isfinite(duration)
            checkpoint_map = {p['step']: p['checkpoint'] for p in receipt.get('checkpoint_records', [])}
            reveals = []
            for step, point in sorted(points.items()):
                if not (prev < step <= target or (prev == 0 and step == 0)):
                    continue
                value = {'step': step, 'score': float(point['score']),
                         'paired_se': float(point.get('paired_se', point.get('conditional_se', 0.02))),
                         'segment_terminal': step == target, 'receipt_sha256': receipt_sha}
                if reviewed:
                    value['FIT_local_score'] = rpoints[step]['FIT_local_score']
                if step in checkpoint_map:
                    value['checkpoint_reference'] = checkpoint_map[step]['path']
                    value['checkpoint_sha256'] = checkpoint_map[step]['sha256']
                elif step == target:
                    value['checkpoint_reference'] = receipt['checkpoint']
                    value['checkpoint_sha256'] = receipt['checkpoint_sha256']
                elif step == 0 and initialization == 'saved_function':
                    value['checkpoint_reference'] = packet_info[scope]['source_checkpoint']
                    value['checkpoint_sha256'] = packet_info[scope]['source_sha256']
                reveals.append(value)
            assert reveals and reveals[-1]['step'] == target
            segments.append({'start': prev, 'target': target, 'updates': target - prev,
                             'observed_elapsed_seconds': duration, 'reveals': reveals,
                             'receipt': str(receipt_path), 'receipt_sha256': receipt_sha,
                             'checkpoint_reference': receipt['checkpoint'],
                             'checkpoint_sha256': receipt['checkpoint_sha256']})
            bound_receipts.append({'path': str(receipt_path), 'sha256': receipt_sha})
            prev = target
        assert prev == chain['steps']
        chains[name] = {'name': name, 'scope': scope, 'arm': arm,
                        'protocol': {'initialization': initialization, 'minimum_updates': minimum,
                                     'segment_targets': targets, 'checkpoint_steps': freeze.get('checkpoint_points', freeze.get('additional_checkpoints'))},
                        'segments': segments}
    return {'batch': batch, 'chains': chains, 'workers': freeze['max_workers'],
            'total_recorded_updates': sum(c['segments'][-1]['target'] for c in chains.values()),
            'observed_controller_elapsed_seconds': completed['elapsed_seconds'],
            'source_freeze_path': str(folder / 'FREEZE.json'),
            'source_freeze_sha256': sha_bytes((folder / 'FREEZE.json').read_bytes()),
            'receipt_bindings': bound_receipts,
            'feedback_protocol': 'Receipt completion reveals all checkpoints from that segment together',
            'service_duration_assumption': 'Fixed observed end-to-end segment durations under original concurrency; reordered elapsed time is conditional replay, not new measured throughput'}


def call_policy(policy, state, context):
    view = validate_visible_state(state)
    frozen = digest(view)
    action = policy(view, copy.deepcopy(context))
    assert digest(view) == frozen, 'Policy mutated its visible prefix'
    assert action['action'] in {'continue', 'stop', 'stop_retaining_incumbent', 'administrative_cap'}
    if action['action'] == 'continue':
        assert action['target'] > state['completed_updates']
        assert action['target'] in state['protocol']['segment_targets']
    return action


def score_snapshot(states):
    best_scope = {}
    best_chain = {}
    for name, state in states.items():
        if state['points']:
            p = max(state['points'], key=lambda p: p['score'])
            best_chain[name] = p['score']
            best_scope[state['scope']] = max(best_scope.get(state['scope'], -math.inf), p['score'])
    return {'covered_scopes': len(best_scope), 'visible_best_by_scope': best_scope,
            'visible_best_by_chain': best_chain,
            'mean_best_visible_scope_score': sum(best_scope.values()) / len(best_scope) if best_scope else None}


def replay(history, policy_name, update_budget=None, workers=None):
    policy = policy_load(policy_name)
    workers = history['workers'] if workers is None else workers
    budget = history['total_recorded_updates'] if update_budget is None else update_budget
    states = {n: {'name': n, 'scope': c['scope'], 'arm': c['arm'], 'protocol': copy.deepcopy(c['protocol']),
                  'completed_updates': 0, 'completed_segments': 0, 'points': [],
                  'seconds_per_update': 1.0, 'status': 'queued'}
              for n, c in history['chains'].items()}
    pending = []
    events = []
    observations = []
    now = 0.0
    reserved_updates = 0
    finished_updates = 0
    worker_seconds = 0.0
    serial = 0
    unsupported = []
    final_actions = {}
    curves = [{'time_seconds': 0.0, 'finished_updates': 0, 'reserved_updates': 0,
               'consumed_worker_seconds': 0.0, **score_snapshot(states)}]
    while True:
        context = {'completed_time_seconds': now, 'remaining_update_budget': budget - reserved_updates,
                   'worker_limit': workers, 'visible_frontier': score_snapshot(states)}
        queue = []
        for name, state in states.items():
            if state['status'] != 'queued':
                continue
            action = call_policy(policy, state, context)
            final_actions[name] = action
            if action['action'] != 'continue':
                state['status'] = action['action']
                events.append({'event': 'stop', 'time': now, 'chain': name, 'visible_prefix_hash': digest(state['points']), 'action': action})
            else:
                queue.append((float(action.get('priority', 0.0)), name, action))
        queue.sort(key=lambda v: (-v[0], v[1]))
        for _, name, action in queue:
            if len(pending) >= workers:
                break
            state = states[name]
            candidates = [s for s in history['chains'][name]['segments']
                          if s['start'] == state['completed_updates'] and s['target'] == action['target']]
            if not candidates:
                state['status'] = 'unsupported'
                request = {'chain': name, 'start': state['completed_updates'], 'target': action['target'],
                           'score': None, 'cost': None, 'reason': 'No observed branch/continuation receipt'}
                unsupported.append(request)
                events.append({'event': 'unsupported', 'time': now, **request})
                continue
            segment = candidates[0]
            if reserved_updates + segment['updates'] > budget:
                state['status'] = 'budget_stop'
                events.append({'event': 'budget_stop', 'time': now, 'chain': name, 'requested_updates': segment['updates']})
                continue
            # Only the engine sees the segment duration/outcome. Policy sees a
            # cost estimate formed from its last COMPLETED segment, never this.
            serial += 1
            reserved_updates += segment['updates']
            state['status'] = 'running'
            heapq.heappush(pending, (now + segment['observed_elapsed_seconds'], serial, name, segment))
            events.append({'event': 'admit', 'time': now, 'chain': name, 'start': state['completed_updates'],
                           'target': action['target'], 'active_workers': len(pending),
                           'reserved_updates': reserved_updates, 'visible_prefix_hash': digest(state['points']),
                           'visible_point_count': len(state['points']), 'action': action})
        if not pending:
            break
        now, _, name, segment = heapq.heappop(pending)
        state = states[name]
        state['points'].extend(copy.deepcopy(segment['reveals']))
        state['completed_updates'] = segment['target']
        state['completed_segments'] += 1
        state['seconds_per_update'] = segment['observed_elapsed_seconds'] / segment['updates']
        state['status'] = 'queued'
        finished_updates += segment['updates']
        worker_seconds += segment['observed_elapsed_seconds']
        visible_hash = digest(state['points'])
        events.append({'event': 'feedback', 'time': now, 'chain': name, 'target': segment['target'],
                       'delivered_steps': [p['step'] for p in segment['reveals']],
                       'receipt_sha256': segment['receipt_sha256'], 'visible_prefix_hash': visible_hash})
        observations.append({'chain': name, 'delivered_at_conditional_seconds': now,
                             'receipt_sha256': segment['receipt_sha256'],
                             'points': copy.deepcopy(segment['reveals'])})
        curves.append({'time_seconds': now, 'finished_updates': finished_updates,
                       'reserved_updates': reserved_updates, 'consumed_worker_seconds': worker_seconds,
                       **score_snapshot(states)})
    snapshot = score_snapshot(states)
    retained = {n: retained_record(s) for n, s in states.items()}
    return {'batch': history['batch'], 'policy': policy_name, 'worker_limit': workers,
            'update_budget': budget, 'actual_replayed_launched_updates': reserved_updates,
            'actual_replayed_finished_updates': finished_updates,
            'observed_service_worker_seconds_consumed': worker_seconds,
            'conditional_replay_elapsed_seconds': now,
            'observed_original_controller_elapsed_seconds': history['observed_controller_elapsed_seconds'],
            'duration_scope': history['service_duration_assumption'], **snapshot,
            'retained': retained, 'final_actions': final_actions,
            'statuses': {n: s['status'] for n, s in states.items()},
            'score_vs_cost_curve': curves, 'events': events, 'observations': observations,
            'unsupported_requests': unsupported,
            'next_structural_branch_request': branch_request(list(states.values())),
            'unknown_branch_reward': None, 'worlds_independent': False,
            'training_noise_calibrated': False, 'unbiased_policy_gain_claimed': False}


def critic_and_select(histories, results):
    analyses = {}
    incumbent = 'incumbent'
    for name in POLICIES:
        full = {b: results[(b, name, 1.0)] for b in histories}
        base = {b: results[(b, incumbent, 1.0)] for b in histories}
        preserved = all(
            all(run['visible_best_by_chain'].get(c, -math.inf) >= s - 1e-10
                for c, s in base[b]['visible_best_by_chain'].items()) for b, run in full.items())
        supported = not any(run['unsupported_requests'] for run in full.values())
        workers_cost = sum(run['observed_service_worker_seconds_consumed'] for run in full.values())
        base_cost = sum(run['observed_service_worker_seconds_consumed'] for run in base.values())
        budget_noninferior = True
        comparisons = []
        for b in histories:
            for fraction in [0.25, 0.5, 1.0]:
                run, prior = results[(b, name, fraction)], results[(b, incumbent, fraction)]
                ge = (run['covered_scopes'] >= prior['covered_scopes'] and all(
                    run['visible_best_by_scope'].get(scope, -math.inf) >= score - 1e-10
                    for scope, score in prior['visible_best_by_scope'].items()))
                budget_noninferior &= ge
                comparisons.append({'batch': b, 'fraction': fraction, 'noninferior_visible_frontier': ge,
                                    'candidate_updates': run['actual_replayed_launched_updates'],
                                    'incumbent_updates': prior['actual_replayed_launched_updates'],
                                    'candidate_scope_scores': run['visible_best_by_scope'],
                                    'incumbent_scope_scores': prior['visible_best_by_scope']})
        analyses[name] = {'all_observed_chain_incumbents_preserved': preserved,
                          'all_requested_completed_actions_supported': supported,
                          'score_vs_predeclared_budget_noninferior': budget_noninferior,
                          'observed_service_worker_seconds': workers_cost,
                          'worker_seconds_saved_vs_incumbent': base_cost - workers_cost,
                          'budget_comparisons': comparisons,
                          'critic': {'accepted_scope': 'Bounded resource heuristic on related completed histories only',
                                     'selection_is_adaptive_to_these_histories': True,
                                     'discovery_trees_are_reused_folds_and_related_not_independent': True,
                                     'independent_training_noise_not_calibrated': True,
                                     'drawdown_margin_is_not_a_significance_test': True,
                                     'early_stopping_can_miss_late_recovery_on_new_mechanisms': True,
                                     'current_SAM_protocol_must_remain_fixed': True,
                                     'full_Dream_RSI_RRSI_claim': False}}
    eligible = [n for n in POLICIES if analyses[n]['all_observed_chain_incumbents_preserved']
                and analyses[n]['all_requested_completed_actions_supported']
                and analyses[n]['score_vs_predeclared_budget_noninferior']]
    selected = min(eligible, key=lambda n: (analyses[n]['observed_service_worker_seconds'], POLICIES.index(n)))
    improvement = (selected != incumbent and analyses[selected]['worker_seconds_saved_vs_incumbent'] > 0)
    return {'schema': 'policy_evolution_selection_v1', 'incumbent': incumbent,
            'selected_policy': selected if improvement else incumbent,
            'incumbent_retained': True, 'candidate_resource_edit_accepted': improvement,
            'selection_rule': 'Preserve every observed chain best and visible scope frontier at fixed budgets, then minimize actual observed segment worker-seconds',
            'budgets_declared_before_this_replay': [0.25, 0.5, 1.0],
            'budget_declaration_is_not_pre_registration_before_history_was_collected': True,
            'evaluations': analyses,
            'scientific_claim': 'Conditional completed-history resource saving; no new model score gain, statistical policy superiority, or organizer acceptance'}


def code_boundary_check():
    allowed_imports = {'policy_api', 'incumbent', 'incumbent_energy_snapshot', 'incumbent_saved_snapshot', 'numpy'}
    forbidden_calls = {'open', 'read_text', 'read_bytes', 'write_text', 'write_bytes', 'load', 'loads',
                       'eval', 'exec', 'compile', '__import__', 'Popen', 'run', 'system', 'getenv'}
    checked = []
    for path in list((HERE / 'policies').glob('*.py')) + list(HERE.glob('incumbent_*_snapshot.py')):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(a.name in allowed_imports for a in node.names), 'Unapproved policy import'
            if isinstance(node, ast.ImportFrom):
                assert node.module in allowed_imports, 'Unapproved policy import'
            if isinstance(node, ast.Call):
                name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else None
                assert name not in forbidden_calls, 'Policy attempted external or raw-data capability'
        checked.append({'path': str(path), 'sha256': sha_bytes(path.read_bytes())})
    return checked


def focused_checks(histories):
    checked_codes = code_boundary_check()
    cold = histories['conditional_energy_v2']
    sample = next(iter(cold['chains'].values()))
    initial = {'name': sample['name'], 'scope': sample['scope'], 'arm': sample['arm'],
               'protocol': sample['protocol'], 'completed_updates': 0, 'completed_segments': 0,
               'points': [], 'seconds_per_update': 1.0, 'status': 'queued'}
    first = copy.deepcopy(initial)
    first.update(points=copy.deepcopy(sample['segments'][0]['reveals']), completed_updates=6000,
                 completed_segments=1, seconds_per_update=0.2)
    try:
        bad = copy.deepcopy(first)
        bad['points'].append({'step': 12000, 'score': 100.0})
        validate_visible_state(bad)
        raise AssertionError('future point accepted')
    except AssertionError as error:
        assert str(error) != 'future point accepted'
    original_run = replay(cold, 'retained_frontier')
    poisoned = copy.deepcopy(cold)
    for chain in poisoned['chains'].values():
        for segment in chain['segments'][1:]:
            for point in segment['reveals']:
                point['score'] = 777.0
    poisoned_run = replay(poisoned, 'retained_frontier')
    assert original_run['events'] == poisoned_run['events'], 'Hidden future affected stopping actions'
    incumbent_run = replay(cold, 'incumbent')
    poisoned_incumbent = replay(poisoned, 'incumbent')
    changed_time = min(e['time'] for e in incumbent_run['events'] if e['event'] == 'feedback' and e['target'] == 12000)
    assert [e for e in incumbent_run['events'] if e['time'] < changed_time] == [e for e in poisoned_incumbent['events'] if e['time'] < changed_time]
    for run in [original_run, incumbent_run]:
        assert max((e.get('active_workers', 0) for e in run['events']), default=0) <= cold['workers']
        assert run['actual_replayed_launched_updates'] <= run['update_budget']
        assert all(e.get('visible_point_count') == 0 for e in run['events'] if e['event'] == 'admit' and e['start'] == 0)
        assert all(e['delivered_steps'] == [0, 500, 2000, 6000] for e in run['events'] if e['event'] == 'feedback' and e['target'] == 6000)
    truncated = copy.deepcopy(cold)
    for c in truncated['chains'].values():
        c['segments'] = c['segments'][:1]
    unsupported = replay(truncated, 'incumbent')
    assert len(unsupported['unsupported_requests']) == len(cold['chains'])
    assert all(u['score'] is None and u['cost'] is None for u in unsupported['unsupported_requests'])
    assert unsupported['actual_replayed_launched_updates'] == 54000
    rising = copy.deepcopy(first)
    for point, value in zip(rising['points'], [82.0, 88.0, 93.0, 96.0]):
        point['score'] = value
    assert call_policy(policy_load('retained_frontier'), rising, {})['action'] == 'continue'
    floor = copy.deepcopy(first)
    floor['protocol']['minimum_updates'] = 12000
    assert call_policy(policy_load('retained_frontier'), floor, {})['target'] == 12000
    assert original_run['next_structural_branch_request']['score'] is None
    assert original_run['next_structural_branch_request']['replay_support'] == 'unsupported_unobserved_branch'
    assert sha_bytes(SAM_FREEZE.read_bytes()) == SAM_SHA, 'Active SAM freeze changed during evolution'
    valid_receipt = {'schema': 'local_own_inner_feedback_receipt_v1',
        'source_freeze_sha256': cold['source_freeze_sha256'], 'execution_valid': True, 'own_inner_only': True,
        'chain': sample['name'], 'scope': sample['scope'], 'points': copy.deepcopy(sample['segments'][0]['reveals']),
        'completed_updates': 6000, 'elapsed_seconds': sample['segments'][0]['observed_elapsed_seconds'],
        'controller_elapsed_seconds': sample['segments'][0]['observed_elapsed_seconds'],
        'worker_receipt_sha256': sample['segments'][0]['receipt_sha256']}
    validate_completed_receipt(valid_receipt, cold['source_freeze_sha256'], sample['protocol'], start=0)
    for where in ['receipt', 'point']:
        bad = copy.deepcopy(valid_receipt)
        (bad if where == 'receipt' else bad['points'][0])['unregistered_label_list'] = [1, 2]
        try:
            validate_completed_receipt(bad, cold['source_freeze_sha256'], sample['protocol'], start=0)
            raise AssertionError('extra label list accepted')
        except AssertionError as error:
            assert str(error) != 'extra label list accepted'
    return {'schema': 'policy_evolution_focused_checks_v1', 'passed': True,
            'checks': {'visible_prefix_schema': True, 'future_point_rejected': True,
                       'hidden_future_poison_does_not_change_prefix_decisions': True,
                       'all_initial_checkpoint_feedback_delivered_at_6000_receipt_only': True,
                       'concurrency_and_reserved_budget_bound': True,
                       'unknown_continuations_have_null_score_and_cost': True,
                       'rising_curve_protected': True, 'freeze_minimum_cannot_be_shortened': True,
                       'unknown_structural_branch_not_assigned_reward': True,
                       'policy_has_no_raw_data_files_process_network_capability': True,
                       'completed_receipt_and_point_have_scalar_only_field_whitelists': True,
                       'arbitrary_label_list_extra_fields_rejected_before_write': True,
                       'active_SAM_f0_freeze_unchanged': True},
            'policy_code_bindings': checked_codes, 'active_SAM_freeze_sha256': SAM_SHA,
            'not_full_training_audit': True}


def family_sensitivity(histories):
    """Locked-code leave-one-family sensitivity, never a new candidate search.

The candidate source was authored after full history inspection. Removing a
family now cannot erase that exposure; this is NOT out-of-sample validation.
"""
    records = []
    for batch, original in histories.items():
        for family in sorted({c['arm'] for c in original['chains'].values()}):
            train_histories = copy.deepcopy(histories)
            train = train_histories[batch]
            train['chains'] = {n: c for n, c in train['chains'].items() if c['arm'] != family}
            train['total_recorded_updates'] = sum(c['segments'][-1]['target'] for c in train['chains'].values())
            training_results = {}
            for b, history in train_histories.items():
                for name in POLICIES:
                    for fraction in [0.25, 0.5, 1.0]:
                        training_results[(b, name, fraction)] = replay(history, name,
                            int(history['total_recorded_updates'] * fraction))
            picked = critic_and_select(train_histories, training_results)['selected_policy']
            omitted = copy.deepcopy(original)
            omitted['chains'] = {n: c for n, c in omitted['chains'].items() if c['arm'] == family}
            omitted['total_recorded_updates'] = sum(c['segments'][-1]['target'] for c in omitted['chains'].values())
            candidate, baseline = replay(omitted, picked), replay(omitted, 'incumbent')
            records.append({'omitted_batch': batch, 'omitted_family': family,
                'selected_from_remaining_related_history': picked,
                'omitted_family_updates': candidate['actual_replayed_launched_updates'],
                'incumbent_updates': baseline['actual_replayed_launched_updates'],
                'observed_worker_seconds': candidate['observed_service_worker_seconds_consumed'],
                'incumbent_observed_worker_seconds': baseline['observed_service_worker_seconds_consumed'],
                'all_omitted_observed_chain_best_preserved': all(candidate['visible_best_by_chain'].get(n, -math.inf) >= s - 1e-10
                    for n, s in baseline['visible_best_by_chain'].items()),
                'unsupported_omitted_continuations': candidate['unsupported_requests'],
                'related_reused_threefold_scopes': True,
                'out_of_sample_estimate': False})
    return {'schema': 'locked_policy_leave_one_family_sensitivity_v1', 'records': records,
            'policy_codes_and_thresholds_changed': False, 'selection_replaced_by_diagnostic': False,
            'no_new_unobserved_outcomes_invented': True,
            'critical_limit': 'All candidate code was authored after inspecting the complete history; these leave-one-family passes expose transport/censoring sensitivity only, and do not undo adaptive selection bias or create independent unseen structures'}


def main():
    assert str(Path(sys.executable).resolve()).lower() == r'd:\python\python.exe', 'Only authorized Python'
    assert sys.flags.dont_write_bytecode, 'Run with -B'
    assert sys.flags.utf8_mode, 'Run with -X utf8'
    HERE.mkdir(parents=True, exist_ok=True)
    directive = STUDY / 'USER_RESEARCH_AUTONOMY_CORRECTION.json'
    if directive.exists():
        read_json(directive)
    correction = read_json(WORKSPACE / 'research/bold_search_20261002/RSI_ORCHESTRATION_CORRECTION_PROPOSAL.json')
    interface_review = read_json(HERE / 'ROOT_POLICY_INTERFACE_REVIEW.json')
    read_json(SAM_FREEZE)
    assert sha_bytes(SAM_FREEZE.read_bytes()) == SAM_SHA
    histories = {
        'episode_risk_v1': make_history('episode_risk_v1', STUDY, 'saved_function', 2000,
                                        [2000, 4000, 6000], STUDY / 'ROOT_FIRST_GPU_BATCH_CLOSED.json'),
        'conditional_energy_v2': make_history('conditional_energy_v2', STUDY / 'conditional_energy_v2', 'cold', 6000,
                                               [6000, 12000, 20000], STUDY / 'conditional_energy_v2/reviews/ROOT_CONDITIONAL_ENERGY_BATCH_CLOSED.json')}
    history_sha = write_json('DISCOVERY_HISTORY.json', {'schema': 'completed_aggregate_discovery_tree_v1',
        'histories': histories, 'primary_source_refs_from_root_verified_correction': correction['verified_primary_sources'],
        'no_external_runner_executed': True, 'no_gradient_update_of_LLM': True,
        'history_all_scores_real_aggregate_own_inner': True})
    checks = focused_checks(histories)
    checks_sha = write_json('CHECKS.json', checks)
    results = {}
    summaries = []
    for batch, history in histories.items():
        for name in POLICIES:
            for fraction in [0.25, 0.5, 1.0]:
                budget = int(history['total_recorded_updates'] * fraction)
                run = replay(history, name, budget)
                results[(batch, name, fraction)] = run
                file = 'replays/' + batch + '__' + name + '__budget' + str(fraction).replace('.', '_') + '.json'
                run_sha = write_json(file, run)
                summaries.append({k: run[k] for k in ['batch', 'policy', 'worker_limit', 'update_budget',
                    'actual_replayed_launched_updates', 'observed_service_worker_seconds_consumed',
                    'conditional_replay_elapsed_seconds', 'covered_scopes', 'visible_best_by_scope']}
                    | {'path': str(HERE / file), 'sha256': run_sha})
    selection = critic_and_select(histories, results)
    selected = selection['selected_policy']
    selection_sha = write_json('SELECTION_AND_CRITIC.json', selection)
    write_json('FAMILY_TRANSFER_DIAGNOSTIC.json', family_sensitivity(histories))
    source_hashes = {str(p.relative_to(HERE)).replace('\\', '/'): sha_bytes(p.read_bytes())
                     for p in sorted(HERE.rglob('*.py'))}
    manifest_sha = write_json('CODE_MANIFEST.json', {'source_hashes': source_hashes,
                                                  'frozen_parent_policy_bindings': SOURCE_BINDINGS})
    full = [results[(batch, selected, 1.0)] for batch in histories]
    incumbent_full = [results[(batch, 'incumbent', 1.0)] for batch in histories]
    decision = {'schema': 'deployable_policy_decision_v1', 'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'selected_policy': selected, 'selected_code_path': str(HERE / 'policies' / (selected + '.py')),
        'selected_code_sha256': source_hashes['policies/' + selected + '.py'],
        'policy_api_sha256': source_hashes['policy_api.py'], 'code_manifest_sha256': manifest_sha,
        'history_path': str(HERE / 'DISCOVERY_HISTORY.json'), 'history_sha256': history_sha,
        'selection_and_critic_sha256': selection_sha, 'checks_sha256': checks_sha,
        'source_hashes': source_hashes, 'incumbent_retained_path': str(HERE / 'policies/incumbent.py'),
        'deployable': checks['passed'], 'deployment_scope': 'Future newly authored freeze only; active SAM f0 and historical freezes are immutable',
        'training_launched_by_this_program': False,
        'active_training_noise_calibration': 'not calibrated',
        'blocked_existing_freezes': [],
        'resource_result': {'incumbent_replayed_updates': sum(r['actual_replayed_launched_updates'] for r in incumbent_full),
                            'selected_replayed_updates': sum(r['actual_replayed_launched_updates'] for r in full),
                            'incumbent_observed_segment_worker_seconds': sum(r['observed_service_worker_seconds_consumed'] for r in incumbent_full),
                            'selected_observed_segment_worker_seconds': sum(r['observed_service_worker_seconds_consumed'] for r in full),
                            'all_observed_best_checkpoints_preserved': selection['evaluations'][selected]['all_observed_chain_incumbents_preserved']},
        'future_freeze_consumption_contract': {'schema_required': 'future_freeze_v1',
            'explicit_fields_required': ['policy_evolution_adopted', 'policy_decision_sha256', 'policy_code_sha256',
                                        'policy_history_sha256', 'policy_name', 'protocol', 'max_workers', 'total_update_budget'],
            'future_freeze_must_lock_minimum_before_feedback': True,
            'supported_exact_resource_protocols': SUPPORTED_PROTOCOLS,
            'different_resource_protocol_requires_new_policy_and_replay_decision': True,
            'new_model_structure_under_same_protocol_not_given_historical_reward': True,
            'current_SAM_f0_not_replaced': True,
            'unknown_branch_scoring': 'unsupported until completed real own-inner feedback',
            'invalid_execution': 'not a model negative reward'},
        'root_initial_interface_defects_preserved': str(HERE / 'ROOT_POLICY_INTERFACE_REVIEW.json'),
        'interface_repair_requirements': ['Exact replay-supported resource protocol',
            'Actions bound to scheduler input state hash, current source freeze and selected policy/decision identities',
            'One exclusive consumption claim per input state; queued/start/unique reservations and final budget/slot checks',
            'Closed scalar receipt/point field whitelist; finite numbers and hash-bound checkpoint/source/scope references'],
        'limitations': ['Related reused own-inner discovery trees; adaptive policy development and selection use the same historical resource record',
                        'No independent worlds, training noise calibration or unbiased statistical policy improvement established',
                        'Segment service times are observed; reordered concurrency elapsed times are fixed-service conditional simulations',
                        'New branches, new models and counterfactual unrecorded continuation have no replay score',
                        'Adapter accepts only the exact two replay-supported resource protocols; arbitrary minimum/segment/checkpoint schedules are rejected',
                        'Current SAM execution failure is absent from rewards; active fixed protocol cannot be edited',
                        'Dream-RSI full upstream release is preparing; this is a local policy-development/replay/selection/deployment-interface adaptation, not full paper reproduction']}
    decision['blocked_existing_freezes'] = [{'path': str(SAM_FREEZE), 'sha256': SAM_SHA}] + [
        {'path': h['source_freeze_path'], 'sha256': h['source_freeze_sha256']} for h in histories.values()]
    decision_sha = write_json('DEPLOYABLE_DECISION.json', decision)
    write_json('REPLAY_SUMMARY.json', {'schema': 'policy_evolution_replay_summary_v1', 'runs': summaries,
        'selected_policy': selected, 'decision_sha256': decision_sha, 'resource_result': decision['resource_result'],
        'selection_is_resource_saving_not_model_score_gain': True})
    reads_by_path = {r['path']: r for r in READS}
    write_json('ISOLATION_AND_INPUT_BINDINGS.json', {'schema': 'policy_evolution_isolation_v1',
        'all_read_inputs': list(reads_by_path.values()), 'raw_prediction_array_or_checkpoint_or_truth_reads': 0,
        'allowed_workspace': str(WORKSPACE), 'forbidden_path_components': sorted(FORBIDDEN_PARTS),
        'external_API_calls': 0, 'GPU_or_remote_jobs_started': 0,
        'source_freezes_unchanged': all(sha_bytes(Path(h['source_freeze_path']).read_bytes()) == h['source_freeze_sha256'] for h in histories.values()),
        'active_SAM_freeze_unchanged': sha_bytes(SAM_FREEZE.read_bytes()) == SAM_SHA})
    write_json('EVOLUTION_LINEAGE.json', {'schema': 'model_authored_policy_revision_lineage_v1',
        'author': 'Current Codex model; source-code edits conditioned on completed aggregate history, no gradient update',
        'history_sha256': history_sha, 'parent_policy': 'incumbent',
        'revisions': [{'name': 'retained_frontier', 'parent': 'incumbent',
            'component_diff': 'Add visible drawdown gate after declared cold minimum; retain checkpoint and issue unscored structural-branch request',
            'hypothesis': 'Prolonged continuation after two visible losses can be replaced by new structure without losing observed best',
            'code_sha256': source_hashes['policies/retained_frontier.py'],
            'critic_result': selection['evaluations']['retained_frontier']},
            {'name': 'diagnostic_unlock', 'parent': 'retained_frontier',
            'component_diff': 'Require two independent delivered receipts before pruning, preserving one diagnostic continuation',
            'hypothesis': 'A within-receipt peak may be too aggressive a stop signal for a slow-learning new mechanism',
            'code_sha256': source_hashes['policies/diagnostic_unlock.py'],
            'critic_result': selection['evaluations']['diagnostic_unlock']}],
        'selected': selected, 'selection_sha256': selection_sha, 'new_branch_reward_is_unsupported': True,
        'no_mode_seed_or_learning_rate_sweep': True})
    print(json.dumps({'selected': selected, 'history_receipts': sum(len(h['receipt_bindings']) for h in histories.values()),
                      'checks_passed': True, 'decision': str(HERE / 'DEPLOYABLE_DECISION.json'),
                      'decision_sha256': decision_sha, 'resource_result': decision['resource_result']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
