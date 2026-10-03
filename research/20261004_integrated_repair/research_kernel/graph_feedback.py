"""Metadata-only graph result consumption and exact-recipe queue decisions.

Opaque arrays and MODEL.json are streamed for SHA256 only, never deserialized.
This module imports neither graph callers nor numerical backends, launches no
process, and never dispatches a fit. All reusable-dev conclusions are LOCAL ONLY.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
from pathlib import Path
import re

try:
    from . import boundaries as b
    from . import search_policy as p
except ImportError:
    import boundaries as b
    import search_policy as p

ARMS = ('onehop_raw_labels', 'screened_multihop_labels')
STAGES = ('selected', 'refit')
KEYS = {a + '/' + s for a in ARMS for s in STAGES}
FILES = {'MODEL.json', 'INPUT.npz', 'EXPECTED.npy', 'CURVES.json', 'SETTINGS.json'}
FIELDS = sorted(('fit_x', 'fit_time', 'fit_ids', 'names', 'query_x', 'query_parent', 'query_ids'))
UNITS = {'Iron': 'ton', 'Time': 'minute'}
SCI = '3b8165b694247bfa9ec02f8738817e975b54cd0659f4aa8a6dc815da31ea4814'
SCOPE = 'LOCAL_ONLY_ALL_DEV_PREVIOUSLY_USED'


class FeedbackError(ValueError):
    pass


def require(ok, message):
    if not ok:
        raise FeedbackError(message)


def read(path):
    # Deny nonfinite JSON even in a field the decision would otherwise ignore.
    def invalid(value):
        raise FeedbackError('Nonfinite JSON constant: ' + value)
    with Path(path).open(encoding='utf-8-sig') as f:
        value = json.load(f, parse_constant=invalid)
    require(isinstance(value, dict), 'Metadata object required: ' + Path(path).name)
    return value


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def inside(base, path):
    base, path = Path(base).resolve(), Path(path).resolve()
    require(path.is_relative_to(base), 'Path escapes capsule/write root')
    return path


def verify_file(path, expected, audit):
    require(isinstance(expected, str) and re.fullmatch('[0-9a-f]{64}', expected), 'Full SHA256 required')
    actual = sha(path)
    require(actual == expected, 'File SHA256 mismatch: ' + str(path))
    audit[str(Path(path).resolve())] = actual
    return actual


def equal(record, **expected):
    for key, value in expected.items():
        actual = record.get(key)
        if type(value) in (bool, int):
            require(type(actual) is type(value), 'Genuine bool/int required: ' + key)
        require(actual == value, 'Metadata mismatch: ' + key)


def count(value, label):
    require(type(value) is int and value >= 0, 'Nonnegative integer counter: ' + label)
    return value


def fixed_from_source(path):
    tree = ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    values = [ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
              and any(isinstance(t, ast.Name) and t.id == 'FIXED' for t in n.targets)]
    require(len(values) == 1 and isinstance(values[0], dict), 'One literal scientific FIXED config required')
    # Force finite JSON without importing/executing the scientific source.
    b.canonical_hash(values[0])
    return values[0]


def scientific_recipe(science_sha, fixed, parent_recipe):
    return dict(operation='screened_multihop_labels_vs_onehop_raw_labels',
                edge_semantics='directed', pair_edges=[], full_config=dict(
                    science_sha256=science_sha, fixed=fixed,
                    preprocessing=dict(fit_scope='own_fit_only', named_fields=22,
                        numeric_fields=21, nominal_field='spout_no', nonfinite='own_fit_median_or_zero',
                        scale='own_fit_IQR', scale_floor=1e-6, tanh_scale_multiplier=2,
                        nominal_encoding='own_fit_onehot_with_unknown'),
                    fit_graph=dict(metric='squared_euclidean_preprocessed', self_edges=False,
                        neighbor_ties_tolerance=1e-12, bandwidth_floor=1e-6,
                        symmetry='union_directed_neighbor_support', transition='weighted_degree_normalized'),
                    trained_targets=['Time'], units=UNITS,
                    service=dict(Time='positive_inductive_onehop_frozen_field_no_query_labels_or_parent_Time',
                        Iron='exact_same_stage_parent_copy', parent_recipe_hash=parent_recipe,
                        query_block_alignment=False, query_refit=False,
                        row_ids='exclusion_only_not_feature', target_order=['Iron', 'Time'])) )


def resource_proof(record, profile):
    native = record.get('native')
    require(isinstance(native, list) and native, 'Actual native thread receipt required')
    for entry in native:
        equal(entry, num_threads=1)
    resources = record.get('resources', {})
    equal(resources, cap=profile['busy_cap'])
    require(p.finite(resources.get('minimum_free_gib'), 'minimum RAM') >= profile['runtime_free_gib'],
            'Recorded runtime RAM below authorized reserve')
    samples = resources.get('samples')
    require(isinstance(samples, list) and samples, 'Sampled resource receipts required')
    for sample in samples:
        busy = p.finite(sample.get('busy_cores'), 'sample busy cores')
        free = p.finite(sample.get('free_gib'), 'sample free RAM')
        extra = sample.get('additional_cores', 0)
        require(type(extra) is int and extra >= 0, 'Admission core counter')
        require(busy + extra <= profile['busy_cap'], 'Recorded CPU admission exceeded cap')
        require(free >= (profile['preflight_free_gib'] if sample.get('kind') == 'admission'
                         else profile['runtime_free_gib']), 'Recorded resource sample below reserve')


def identity_proof(identity, start, helper, source, arm, stage, seen, helper_path):
    require(identity == start, 'Worker START and terminal identity differ')
    equal(identity, helper_sha256=helper, source_sha256=source)
    require(type(identity.get('pid')) is int and identity['pid'] > 0, 'Actual worker PID required')
    created = p.finite(identity.get('create_time'), 'worker create time')
    require(created > 0, 'Worker create time required')
    key = (identity['pid'], created)
    require(key not in seen, 'State reused a worker process')
    seen.add(key)
    cmd = identity.get('cmdline')
    require(isinstance(cmd, list) and arm in cmd and stage in cmd and '--reservation-token' in cmd,
            'Worker command does not bind arm/stage/reservation')
    require(identity.get('executable') == cmd[0], 'Executable/command provenance mismatch')
    require(len(cmd) >= 9 and Path(cmd[4]).resolve() == Path(helper_path).resolve()
            and cmd[5:7] == [arm, stage], 'Exact frozen helper and arm/stage command required')
    return created


def launch_proof(directory, log_prefix, identity, profile, ready, controller, audit):
    launch = read(directory / 'LAUNCH.json')
    require(all(launch.get(k) == identity[k] for k in ('pid', 'create_time', 'executable', 'cmdline')),
            'Worker launch identity binding')
    reservation_path = directory / (log_prefix + '.RESERVATION.json')
    reservation = read(reservation_path)
    equal(reservation, state='LAUNCHED', start_path=str(directory / 'START.json'),
          budget_gib=profile['worker_budget_gib'], native_threads=1,
          helper_sha256=identity['helper_sha256'], source_sha256=ready['science_sha256'], cmdline=identity['cmdline'])
    require(reservation['identity'] == launch, 'Reservation process differs from launch')
    token_index = identity['cmdline'].index('--reservation-token')
    require(identity['cmdline'][token_index+1] == reservation['token'], 'Reservation token binding')
    equal(reservation['owner'], helper_sha256=ready['source_hashes']['run.py'], source_sha256=ready['science_sha256'])
    require(reservation['owner'] == controller, 'Pair controller ownership differs')
    admission = reservation['admission']
    available = p.finite(admission['free_gib'], 'reservation RAM') - p.finite(admission['outstanding_gib'], 'outstanding RAM')
    require(available >= max(profile['preflight_free_gib'], profile['runtime_free_gib']+profile['worker_budget_gib']),
            'Reservation did not retain reserve plus worker budget')
    require(p.finite(admission['busy_cores'], 'reservation CPU') + count(admission['pending_native'], 'pending native') + 1
            <= profile['busy_cap'], 'Reservation CPU over cap')
    for path in (directory / 'LAUNCH.json', reservation_path):
        audit[str(path)] = sha(path)


def matched(record, boundary):
    return dict(data_hash=record['data_hash'], fit_hash=boundary['fit_hash'],
                query_hash=boundary['query_hash'], fold=boundary['fold'], units=boundary['units'],
                metric='MAE', parent_recipe_hash=record['parent_recipe_hash'],
                parent_stage_hash=record['parent_stage_hash'])


def verify_complete(root, home, report, signal):
    """Independently checks declared provenance and opaque persisted byte hashes.

    Numeric exactness is the four source-bound real cold receipts' assertion;
    no arrays are decoded here. Resource guard is sampled, not continuous.
    """
    audit = {}
    ready = read(home / 'READY.json')
    ready_hash = sha(home / 'READY.json'); audit[str(home / 'READY.json')] = ready_hash
    science = ready['science_sha256']; equal(ready, science_sha256=SCI)
    for relative, digest in ready['source_hashes'].items():
        verify_file(inside(home, home / relative), digest, audit)
    for category in ('external_source_hashes', 'input_hashes'):
        require(ready.get(category), 'Frozen dependency/input hash coverage required')
        for path, digest in ready[category].items():
            verify_file(path, digest, audit)
    verify_file(home / 'science.py', science, audit)
    fold = report['fold']; require(fold in ('dev0', 'dev1'), 'Only declared dev0/dev1 local review supported')
    input_base = root / 'assets/frozen_inputs/data'
    input_roles = dict(data_hash=input_base / 'dataset.npz',
                       parent_stage_hash=input_base / 'parents_w07' / fold / 'metadata.json',
                       parent_predictions_sha256=input_base / 'parents_w07' / fold / 'predictions.npz')
    for path in (*input_roles.values(), input_base / 'protocol.json'):
        require(str(path) in ready['input_hashes'], 'Exact frozen input role absent from READY: ' + path.name)
    equal(report, status='COMPLETE_LOCAL_FIXED_' + fold.upper() + '_GRAPH_PAIR',
          scope=SCOPE, complete=True, target='Time', trained_targets=['Time'], boundary_pass=True,
          matched_comparison_pass=True, actual_fit_calls=4, sparse_solves=2, fresh_states=4,
          epochs=0, optimizer_updates=0, vjp_calls=0, va_truth_decoded=0, official_gain=False,
          science_sha256=science, automatic_dev1_or_fullfit=False,
          requires_root_result_review_before_dev1=True)
    equal(signal, status='NEW_COMPLETE_LOCAL_RESULT_REQUIRES_ROOT_REFLECTION',
          report_sha256=sha(home / 'REPORT.json'), ready_sha256=ready_hash,
          science_sha256=science, actual_fit_calls=4, fold=fold, official_gain=False)
    gate = read(home / 'ROOT_GATE.json'); audit[str(home / 'ROOT_GATE.json')] = sha(home / 'ROOT_GATE.json')
    equal(gate, status='ROOT_APPROVED_FIXED_' + fold.upper() + '_GRAPH_PAIR', ready_sha256=ready_hash,
          fit_calls=4, sparse_solves=2, fresh_states=4, source_accepted=True,
          query_truth_absent_from_fit_worker=True, parent_recipe_hash=ready['parent_recipe_hash'])
    verify_file(home / 'PROVENANCE/GRAPH_DIFFUSION_INDEPENDENT_SOURCE_REVIEW.json', gate['science_peer_review'], audit)
    profile = ready['resource_profile']
    equal(profile, native_threads=1, runtime_free_gib=5, preflight_free_gib=5.9, worker_budget_gib=1.4)
    require(type(profile['busy_cap']) is int and profile['busy_cap'] > 0, 'Authorized cap must be explicit')
    prepared = read(home / 'PREPARED.json'); audit[str(home / 'PREPARED.json')] = sha(home / 'PREPARED.json')
    equal(prepared, status='FIT_ONLY_CAPSULES_READY', actual_fit_calls=0,
          va_targets_decoded=0, selection_b_truth_in_fit_capsule=False)
    resource_proof(prepared, profile)
    require(set(prepared['capsules']) == set(STAGES), 'Exactly two fit-only capsules required')
    capsules = {}
    for stage in STAGES:
        path = home / 'CAPSULES' / (stage + '.json')
        verify_file(path, prepared['capsules'][stage], audit)
        record = read(path); boundary = record['stage_boundary']
        equal(record, science_sha256=science, parent_recipe_hash=ready['parent_recipe_hash'],
              parent_stage_hash=ready['parent_stage_hash'], actual_fit_calls=0, query_truth_in_capsule=False)
        equal(boundary, stage=stage, fold=fold, fields=FIELDS, trained_targets=['Time'], units=UNITS)
        proof = b.stage_boundary(boundary)
        equal(proof, physical_capsule_attested=True, fit_hash=boundary['fit_hash'], query_hash=boundary['query_hash'])
        equal(ready['expected_stage_rows'][stage], fit=len(boundary['fit_ids']), query=len(boundary['query_ids']))
        require(record['all_fit_targets_decoded_only'] == boundary['fit_ids'], 'Fit target receipt differs from own FIT')
        for key in ('data_hash', 'parent_stage_hash', 'parent_predictions_sha256'):
            require(record[key] == ready['input_hashes'][str(input_roles[key])], 'Capsule input role mismatch: ' + key)
        verify_file(home / 'CAPSULES' / (stage + '.npz'), record['capsule_sha256'], audit)
        capsules[stage] = record
    selected, refit = [capsules[s]['stage_boundary'] for s in STAGES]
    require(set(refit['fit_ids']) == set(selected['fit_ids']) | set(selected['query_ids']), 'TR must equal A plus B')
    require(not set(refit['query_ids']) & (set(selected['fit_ids']) | set(selected['query_ids'])), 'Outer VA boundary')
    pair = read(home / 'PAIR_COMPLETE.json')
    verify_file(home / 'PAIR_COMPLETE.json', report['pair_complete_sha256'], audit)
    equal(pair, status='FIXED_PAIR_SAVED_AND_FOUR_FRESH_STATES_VERIFIED', fit_calls=4, sparse_solves=2,
          fresh_states=4, epochs=0, optimizer_updates=0, vjp_calls=0,
          inner_truth_decoded_in_fit_or_cold=0, outer_scored=False, requires_independent_scorer=True)
    require(set(pair['persisted']) == KEYS and set(pair['cold']) == KEYS, 'Exactly four genuine stage/arm states')
    controller = read(home / 'PAIR_START.json'); audit[str(home / 'PAIR_START.json')] = sha(home / 'PAIR_START.json')
    equal(controller, helper_sha256=ready['source_hashes']['run.py'], source_sha256=science)
    processes, bindings, residuals, fit_times, cold_times = set(), {}, {}, [], []
    settings_by_arm = {}
    for arm in ARMS:
        for stage in STAGES:
            key = arm + '/' + stage; d = home / 'PRIVATE' / key
            pd = pair['persisted'][key]
            verify_file(d / 'PERSISTED.json', pd, audit)
            pers = read(d / 'PERSISTED.json'); solves = int(arm == ARMS[1])
            equal(pers, status='MODEL_INPUT_EXPECTED_CURVES_SAVED_BEFORE_COLD', science_sha256=science,
                  actual_fit_calls=1, sparse_solves=solves, epochs=0, optimizer_updates=0,
                  vjp_calls=0, query_truth_decoded=0, stage_boundary=capsules[stage]['stage_boundary'])
            require(set(pers['files']) == FILES, 'Exactly five persisted files required')
            for filename, digest in pers['files'].items():
                verify_file(d / filename, digest, audit)
            settings = read(d / 'SETTINGS.json')
            equal(settings, arm=arm, stage=stage, science_sha256=science,
                  stage_boundary=capsules[stage]['stage_boundary'], capsule_record_sha256=sha(home / 'CAPSULES' / (stage + '.json')))
            for field in ('parent_recipe_hash', 'parent_stage_hash', 'data_hash'):
                equal(settings, **{field: capsules[stage][field]})
            curves = read(d / 'CURVES.json'); equal(curves, kind='ONE_TERMINAL_FIT_NO_EPOCH_SELECTION', query_metrics_absent=True)
            cert = curves['certificate']
            equal(cert, rows=len(capsules[stage]['stage_boundary']['fit_ids']), arm=arm, solve_calls=solves,
                  epochs=0, optimizer_updates=0, graph_fit_rows_only=True,
                  query_rows_or_labels_in_graph=False, parent_used_in_fit=False, all_targets_from_currentfit=True)
            if solves:
                residual = p.finite(cert.get('system_relative_residual'), 'solve residual')
                require(0 <= residual <= fixed_from_source(home / 'science.py')['solve_relative_residual_max'], 'Unqualified solve residual')
                residuals[key] = residual
            resource_proof(pers, profile)
            fit_created = identity_proof(pers['identity'], read(d / 'START.json'),
                ready['source_hashes']['fit_worker.py'], science, arm, stage, processes, home / 'fit_worker.py')
            launch_proof(d, 'FIT', pers['identity'], profile, ready, controller, audit)
            fit_times.append(fit_created)
            entry = pair['cold'][key]; cp = inside(d, entry['receipt'])
            require(cp.parent.parent == d / (stage + '_COLD_ATTEMPTS') and cp.name == 'RECEIPT.json', 'Cold attempt placement')
            verify_file(cp, entry['sha256'], audit); cold = read(cp)
            equal(cold, status='ONE_FRESH_REAL_STATE_EXACT', science_sha256=science, persisted_sha256=pd,
                  model_sha256=pers['files']['MODEL.json'], input_sha256=pers['files']['INPUT.npz'],
                  expected_sha256=pers['files']['EXPECTED.npy'], actual_fit_calls=0, model_restores=1,
                  query_truth_decoded=0, order_exact=True, batch_exact=True, fresh_exact=True)
            verify_file(cp.parent / 'FRESH.npy', cold['fresh_sha256'], audit)
            require(cold['fresh_sha256'] == cold['expected_sha256'], 'Fresh/expected exact byte hashes differ')
            resource_proof(cold, profile)
            cold_created = identity_proof(cold['identity'], read(cp.parent / 'START.json'),
                ready['source_hashes']['cold_worker.py'], science, arm, stage, processes, home / 'cold_worker.py')
            require(cold_created > fit_created, 'Cold must follow distinct fit process')
            cold_times.append(cold_created)
            require(cold['identity']['cmdline'][7] == cp.parent.name, 'Cold command attempt binding')
            launch_proof(cp.parent, 'COLD', cold['identity'], profile, ready, controller, audit)
            done = read(d / 'COLD_COMPLETE.json')
            equal(done, receipt=str(cp), sha256=entry['sha256'], fresh_path=str(cp.parent / 'FRESH.npy'))
            for metadata in (d / 'START.json', cp.parent / 'START.json', cp.parent / 'LAUNCH.json', d / 'COLD_COMPLETE.json'):
                audit[str(metadata)] = sha(metadata)
            bindings[key] = dict(persisted_sha256=pd, cold_receipt_sha256=entry['sha256'],
                                 fresh_sha256=cold['fresh_sha256'], fit_pid=pers['identity']['pid'], cold_pid=cold['identity']['pid'])
            if stage == 'selected':
                settings_by_arm[arm] = settings
    require(min(cold_times) > max(fit_times), 'Four fits must precede four cold workers')
    expected_match = matched(capsules['selected'], selected)
    require(report['matched'] == expected_match, 'Report did not use same capsule parent/data/scope')
    require(report['fit_query_contract'] == selected, 'Report boundary receipt drift')
    require(report['scored_target_ids'] == selected['query_ids'], 'Scorer targets outside B')
    require(set(report['comparison_proof']) == set(ARMS), 'Both matched proofs required')
    for arm in ARMS:
        settings = settings_by_arm[arm]
        proof = b.matched_comparison(expected_match, matched(settings, settings['stage_boundary']))
        require(report['comparison_proof'][arm] == proof, 'Comparison proof is not reproduced')
    resource_proof(report, profile)
    metrics = report['metrics']; require(set(metrics) == {'parent', *ARMS}, 'Exactly parent/control/treatment metrics')
    names = {'Iron_mae_ton', 'Time_mae_min', 'Iron_wmape', 'Time_wmape'}
    for item in metrics.values():
        require(set(item) == names, 'Native metric schema')
        for value in item.values():
            require(p.finite(value, 'native metric') >= 0, 'Nonnegative metric required')
    for metric in ('Iron_mae_ton', 'Iron_wmape'):
        require(len({metrics[x][metric] for x in metrics}) == 1, 'Iron parent-copy scalar proof mismatch')
    parent, control, treatment = [metrics[x]['Time_mae_min'] for x in ('parent', *ARMS)]
    equal(report, delta_vs_parent=treatment-parent, treatment_minus_control_min=treatment-control,
          proposed_dev1_eligible=treatment < min(parent, control), result_class=b.classify_result(report))
    return dict(ready=ready, fixed=fixed_from_source(home / 'science.py'), matched=expected_match,
                metrics=dict(parent=parent, control=control, treatment=treatment),
                audit=audit, states=bindings, solve_residuals=residuals,
                proof_scope='Declared lineage/source hashes and real cold receipts; opaque bytes only; sampled resource guard')


def decide_graph(recipe, metrics, scope, fold, *, prior=None):
    """Pure decision contract; synthetic values belong only in stdlib fixtures."""
    require(fold in ('dev0', 'dev1'), 'Unsupported fold')
    rid = p.genotype_identity(recipe)
    if fold == 'dev1':
        require(prior and prior.get('fold') == 'dev0' and prior.get('recipe_id') == rid
                and prior.get('dev1_eligible') is True and prior.get('scientific_negative') is False,
                'dev1 requires previous qualified same-recipe dev0 gain')
    objective = p.Objective('Time_MAE', 'minimize', 'minute', ('Time',))
    measured = lambda name, value: p.Measurement('Time_MAE', value, 'minute', scope, name)
    parent = measured('same_capsule_parent', metrics['parent'])
    control = measured('exact_onehop_control', metrics['control'])
    prior_best = min((parent, control), key=lambda m: m.value)
    refs = dict(prior_best=prior_best, strong_parent=parent, exact_control=control)
    decision = p.continuation_decision(recipe, objective,
        p.Evidence('completed', ('Time',), True, True, measured('screened_multihop_treatment', metrics['treatment'])),
        refs, p.Budget(4 if fold == 'dev0' else 8, 8, 'fixed_graph_dev0_plus_one_dev1', 'fit_calls'))
    gain = decision['scientific_outcome'] == 'QUALIFIED_GAIN'
    return dict(decision, fold=fold, dev1_eligible=(gain and fold == 'dev0'),
                fullfit_eligible=(gain and fold == 'dev1'),
                mechanism_evidence_vs_control=metrics['treatment'] < metrics['control'],
                candidate_gain_over_parent=metrics['treatment'] < metrics['parent'],
                dev1_status='ELIGIBLE_PENDING_ROOT_AND_ASTRA_REVIEW' if gain and fold == 'dev0' else 'BLOCKED',
                fullfit_status='ELIGIBLE_PENDING_REVIEWS_AND_SEPARATE_FULLFIT_BUDGET' if gain and fold == 'dev1' else 'BLOCKED',
                root_result_review='PENDING', astra_result_review='PENDING',
                automatic_dispatch=False, official_gain=False, scope=SCOPE)


def non_result(report):
    """No engineering partial or untrained target can produce policy reward."""
    classification = b.classify_result(report)
    require(classification not in ('VALID_LOCAL_GAIN', 'VALID_LOCAL_NEGATIVE'), 'Complete result must pass full verification')
    return dict(status='HOLD_UNQUALIFIED_GRAPH_EVIDENCE', result_class=classification,
                scientific_assessed=False, scientific_negative=False, policy_reward=None,
                dev1_eligible=False, fullfit_eligible=False, automatic_dispatch=False,
                actual_fit_dispatched=False, official_gain=False, scope=SCOPE,
                root_result_review='PENDING', astra_result_review='PENDING')


def write_atomic(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.graph_feedback_tmp')
    with temporary.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False); f.write('\n')
    temporary.replace(path)


def _publish(root, home, receipt):
    write_atomic(root / 'runtime/GRAPH_FEEDBACK.json', receipt)
    write_atomic(home / 'GRAPH_FEEDBACK.json', receipt)
    path = root / 'runtime/QUEUE_DECISIONS.json'
    queue = read(path) if path.exists() else {'schema': 'queue_decisions_v1', 'decisions': {}}
    require(isinstance(queue.get('decisions'), dict), 'Queue schema conflict; refuse overwrite')
    queue['decisions']['graph_diffusion'] = dict(
        recipe_id=receipt.get('recipe_id'), report_sha256=receipt.get('report_sha256'),
        receipt_status=receipt['status'], action=receipt.get('action', 'HOLD_UNQUALIFIED_EVIDENCE'),
        dev1_eligible=receipt['dev1_eligible'], fullfit_eligible=receipt['fullfit_eligible'],
        dev1_status=receipt.get('dev1_status', 'BLOCKED'), fullfit_status=receipt.get('fullfit_status', 'BLOCKED'),
        disable_exact_recipe=receipt.get('disable_exact_recipe', False), disable_family=False,
        disabled_recipe=receipt.get('disabled_recipe'), root_result_review='PENDING', astra_result_review='PENDING',
        automatic_dispatch=False, actual_fit_dispatched=False, scope=SCOPE)
    write_atomic(path, queue)


def consume_graph(root, *, capsule_relative='model_dream/graph_diffusion', review_id='graph_feedback_v2'):
    """Verify, record once, project queue eligibility. Never dispatches training.

    A changed report/signal at a consumed path requires a distinct explicit
    review_id and preserves the first immutable receipt. Same bytes are idempotent.
    Caller serializes consumption (an exclusive stdlib lock rejects concurrency).
    """
    root = Path(root).resolve()
    require(root.name == '20261004_integrated_repair' or root.name.startswith('graph_feedback_fixture_'),
            'Only R3 research root or explicitly named test fixture root')
    require('AI+钢铁3' in root.parts, 'Writes confined to R3')
    home = inside(root, root / capsule_relative)
    require(re.fullmatch('[A-Za-z0-9_-]{1,80}', review_id), 'Explicit safe review id')
    runtime = root / 'runtime'; runtime.mkdir(parents=True, exist_ok=True)
    lock = runtime / 'GRAPH_FEEDBACK_CONSUME.lock'
    try:
        lock_handle = lock.open('x', encoding='utf-8')
    except FileExistsError:
        raise FeedbackError('Consumption lock exists; inspect interrupted/concurrent consumer') from None
    try:
        report_path = home / 'REPORT.json'
        if not report_path.exists():
            registry_path = runtime / 'GRAPH_FEEDBACK_CONSUMED.json'
            if registry_path.exists():
                key = b.canonical_hash(dict(capsule=str(home), review_id=review_id))
                require(key not in read(registry_path)['entries'], 'Consumed report disappeared; preserve prior queue decision')
            receipt = dict(status='GRAPH_REPORT_MISSING_NO_SCIENTIFIC_RESULT', scientific_assessed=False,
                scientific_negative=False, dev1_eligible=False, fullfit_eligible=False,
                policy_reward=None, automatic_dispatch=False, actual_fit_dispatched=False,
                official_gain=False, scope=SCOPE, root_result_review='PENDING', astra_result_review='PENDING')
            _publish(root, home, receipt)
            return receipt
        report_hash = sha(report_path); report = read(report_path)
        fixture = root.name.startswith('graph_feedback_fixture_')
        require(report.get('metadata_fixture', False) is fixture, 'Fixture/actual metadata separation required')
        signal_path = home / 'RESULT_SIGNAL.json'
        require(signal_path.exists(), 'Report requires result signal')
        signal_hash = sha(signal_path); signal = read(signal_path)
        equal(signal, report_sha256=report_hash)
        registry_path = runtime / 'GRAPH_FEEDBACK_CONSUMED.json'
        registry = read(registry_path) if registry_path.exists() else {'schema': 'graph_consumption_v1', 'entries': {}}
        key = b.canonical_hash(dict(capsule=str(home), review_id=review_id))
        previous = registry['entries'].get(key)
        if previous:
            equal(previous, report_sha256=report_hash, signal_sha256=signal_hash,
                  consumer_sha256=sha(__file__), policy_sha256=sha(p.__file__))
        classification = b.classify_result(report)
        if classification in ('VALID_LOCAL_GAIN', 'VALID_LOCAL_NEGATIVE'):
            proof = verify_complete(root, home, report, signal)
            recipe = scientific_recipe(proof['ready']['science_sha256'], proof['fixed'], proof['ready']['parent_recipe_hash'])
            prior = None
            for entry in registry['entries'].values():
                archived_path = inside(runtime, entry['receipt'])
                verify_file(archived_path, entry['receipt_sha256'], {})
                archived = read(archived_path)
                if archived.get('recipe_id') == p.genotype_identity(recipe) and archived.get('fold') == 'dev0':
                    if archived.get('scientific_negative') and report['fold'] == 'dev1':
                        raise FeedbackError('Exact recipe was stopped by qualified dev0; no dev1 continuation')
                    if archived.get('dev1_eligible'):
                        prior = archived
                if (report['fold'] == 'dev1' and archived.get('recipe_id') == p.genotype_identity(recipe)
                        and archived.get('fold') == 'dev1' and entry.get('report_sha256') != report_hash):
                    raise FeedbackError('One fixed-recipe dev1 replication already consumed')
            receipt = decide_graph(recipe, proof['metrics'], b.canonical_hash(proof['matched']), report['fold'], prior=prior)
            receipt.update(status='VERIFIED_LOCAL_GRAPH_RESULT_CONSUMED', result_class=classification,
                recipe=recipe, matched_scope_hash=b.canonical_hash(proof['matched']), metrics=proof['metrics'],
                ready_sha256=sha(home / 'READY.json'), science_sha256=proof['ready']['science_sha256'],
                pair_complete_sha256=report['pair_complete_sha256'], verified_file_hashes=proof['audit'],
                verified_states=proof['states'], solve_residuals=proof['solve_residuals'],
                actual_fit_calls=4, sparse_solves=2, fresh_states=4, cold_actual_fit_calls=0,
                feedback_actual_fit_calls=0, feedback_model_loads=0, feedback_array_decodes=0,
                feedback_label_decodes=0, proof_scope=proof['proof_scope'], policy_reward=receipt['observed_gain'])
        else:
            receipt = non_result(report)
        receipt.update(report_sha256=report_hash, signal_sha256=signal_hash, review_id=review_id,
                       consumer_sha256=sha(__file__), policy_sha256=sha(p.__file__),
                       evidence_origin='GENERATED_STDLIB_METADATA_FIXTURE' if fixture else 'ACTUAL_RESULT_METADATA_AND_OPAQUE_HASHES')
        if previous:
            archive_path = inside(runtime, previous['receipt'])
            verify_file(archive_path, previous['receipt_sha256'], {})
            require(read(archive_path) == receipt, 'Same result changed interpretation; explicit new review required')
            # Repair only missing projections after interrupted publication.
            if not all(path.exists() for path in (runtime / 'GRAPH_FEEDBACK.json', runtime / 'QUEUE_DECISIONS.json', home / 'GRAPH_FEEDBACK.json')):
                _publish(root, home, receipt)
            return dict(receipt, idempotent=True)
        archive_path = runtime / 'GRAPH_FEEDBACK_HISTORY' / (key + '_' + report_hash + '.json')
        require(not archive_path.exists(), 'Unregistered immutable receipt exists; inspect interrupted commit')
        archive_path.parent.mkdir(parents=True, exist_ok=True)
        with archive_path.open('x', encoding='utf-8', newline='\n') as f:
            json.dump(receipt, f, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False); f.write('\n')
        registry['entries'][key] = dict(report_sha256=report_hash, signal_sha256=signal_hash,
            consumer_sha256=sha(__file__), policy_sha256=sha(p.__file__), receipt=str(archive_path), receipt_sha256=sha(archive_path))
        write_atomic(registry_path, registry)
        _publish(root, home, receipt)
        return dict(receipt, idempotent=False)
    finally:
        lock_handle.close()
        lock.unlink()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root'); parser.add_argument('--capsule-relative', default='model_dream/graph_diffusion')
    parser.add_argument('--review-id', default='graph_feedback_v2')
    args = parser.parse_args()
    result = consume_graph(args.root, capsule_relative=args.capsule_relative, review_id=args.review_id)
    # Console output is a safe summary; file hashes/proofs remain in the receipt.
    print(json.dumps({k: result.get(k) for k in ('status', 'result_class', 'action', 'recipe_id',
        'report_sha256', 'dev1_eligible', 'fullfit_eligible', 'scientific_negative', 'idempotent')}, ensure_ascii=False))
