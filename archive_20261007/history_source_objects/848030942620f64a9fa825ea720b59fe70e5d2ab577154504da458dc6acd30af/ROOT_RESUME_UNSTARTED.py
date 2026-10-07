"""Root-only recovery of the exact pair whose two arms NEVER launched.

Source imports and --source-contract are stdlib only. --resume requires fresh
root authority; original science, caller, PAIR_START and PAIR_REPORT stay intact.
This is admission recovery, never a fit retry or a lower resource profile.
"""
import ast
import copy
import hashlib
import importlib.util
import json
import pathlib
import subprocess
import sys
import time
import uuid

sys.dont_write_bytecode = True
H = pathlib.Path(__file__).resolve().parent
P = H.parent
R = P.parents[1]
ARMS = ('uniform', 'decorrelated')
ORIGINAL_HELPER = 'fb0f9215344cff2a43265806843d91325b1bc12bf1603cdfe5f977640292fcc7'
SOURCE = '0422a20bf38d334b5579e9604feef3baab15f9a7b470c9b3d1f806991539b047'
WRAPPER = 'd6fc98935ceaf8926310eb5f253ba0f451c18e2e7db4a33026391e6c1729b18a'
PROFILE = dict(worker_budget_gib=1.4, preimport_minimum_gib=5.9,
               runtime_reserve_gib=5.0, total_logical_core_cap=20,
               native_threads=1, interop_threads=1, seed=2026100309)


def sha(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(pathlib.Path(path).read_text('utf-8-sig'))


def validate_initial(snapshot):
    """Pure prelaunch evidence validation; missing/unknown state fails closed."""
    start, report = snapshot['pair_start'], snapshot['pair_report']
    if snapshot['parent_exited'] is not True:
        raise ValueError('Original pair controller exit not proven')
    if (report.get('status') != 'INCOMPLETE_OR_DEFERRED_NO_RETRAIN'
            or report.get('results') != {} or report.get('pending') != list(ARMS)
            or report.get('persisted_fit_reports') != []
            or report.get('qualified_pair_counters') is not None):
        raise ValueError('Only exact zero-launch original pair may resume')
    for receipt in (start, report['identity']):
        if (receipt.get('helper_sha256') != ORIGINAL_HELPER
                or receipt.get('numeric_source_sha256') != SOURCE
                or receipt.get('main_sha256') != WRAPPER
                or receipt.get('source_sha256') != WRAPPER):
            raise ValueError('Original pair source identity drift')
    if any(start.get(k) != report['identity'].get(k)
           for k in ('pid', 'create_time', 'executable', 'cmdline')):
        raise ValueError('Original pair start/report process identity drift')
    if snapshot['forbidden_paths'] or snapshot['arm_ledger_history']:
        raise ValueError('Any prior arm state/log/launch/reservation forbids fit recovery')
    return True


def ledger_history(original, arm):
    ledger_path = R / 'OWNED_START_RESERVATIONS/LEDGER.json'
    if not ledger_path.exists():
        return []
    ledger = read(ledger_path)
    if ledger.get('schema') != 'root_owned_launch_v1':
        raise ValueError('Reservation ledger schema unknown')
    target = str((H / 'PRIVATE' / arm / 'START.json').resolve()).casefold()
    return [entry for entry in ledger['entries']
            if str(pathlib.Path(entry['start_path']).resolve()).casefold() == target]


def forbidden_arm_paths(arm):
    paths = [H / 'PRIVATE' / arm, H / (arm + '.log'),
             H / (arm + '_LAUNCH.json'), H / (arm + '_RESERVATION.json'),
             H / (arm + '_COLD_FINALIZATION_LAUNCH.json')]
    return [str(path) for path in paths if path.exists()]


def assert_arm_unstarted(original, arm):
    if arm not in ARMS or forbidden_arm_paths(arm) or ledger_history(original, arm):
        raise ValueError('Arm has prior launch/state; no fit retry')


def authority(original):
    original.gate()
    gate = read(H / 'ROOT_RESUME_UNSTARTED_GATE.json')
    if (gate.get('status') != 'ROOT_APPROVED_EXACT_TWO_NEVER_LAUNCHED_ARMS'
            or gate.get('resume_helper_sha256') != sha(__file__)
            or gate.get('original_helper_sha256') != ORIGINAL_HELPER
            or gate.get('arms') != list(ARMS)
            or gate.get('automatic_fit_retry') is not False
            or gate.get('resource_profile') != PROFILE):
        raise ValueError('Root-only unchanged-profile resume authority required')
    for name in ('PAIR_START.json', 'PAIR_REPORT.json'):
        if gate.get('original_pair_bindings', {}).get(name) != sha(H / name):
            raise ValueError('Immutable original pair evidence drift')
    review = (R / gate['review_path']).resolve()
    if not review.is_relative_to((R / 'reviews').resolve()):
        raise ValueError('Resume review path scope')
    if sha(review) != gate['review_sha256'] or read(review).get('resume_source_approved') is not True:
        raise ValueError('Exact approved resume SOURCE review required')
    return gate


def initial_snapshot(original):
    start = read(H / 'PAIR_START.json')
    return dict(pair_start=start, pair_report=read(H / 'PAIR_REPORT.json'),
                parent_exited=original.attempts.inspect_identity(
                    start, original.process_lookup)['exited'],
                forbidden_paths=([str(H / 'PRIVATE')] if (H / 'PRIVATE').exists() else [])
                + [path for arm in ARMS for path in forbidden_arm_paths(arm)],
                arm_ledger_history=[entry for arm in ARMS
                                    for entry in ledger_history(original, arm)])


def complete_pair(original, attempt, results, guard):
    """Invoked only after every launched fit child exited; never calls fit."""
    stages = [read(H / 'PRIVATE' / arm / (stage + '_QUALIFIED_DIAGNOSTICS.json'))
              for arm in ARMS for stage in ('selection', 'refit')]
    qualified = original.qualification.qualify_pair(stages)
    original.write(attempt / 'PAIR_QUALIFIED_COUNTERS.json', qualified)
    for arm in ARMS:
        authority(original)
        guard.admission(additional=1, minimum_gib=5.9)
        command = [sys.executable, '-X', 'utf8', '-B', str(H / 'run.py'), '--resume-cold', arm]
        child = subprocess.Popen(command, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        original.launch_receipt(child, command, H / (arm + '_COLD_FINALIZATION_LAUNCH.json'))
        results[arm]['cold_exit_code'] = child.wait()
        if results[arm]['cold_exit_code'] != 0:
            break
    return qualified


def resume(original):
    # Kernel lock excludes simultaneous recovery controllers. The original
    # reservation ledger additionally rejects duplicate arm START identities.
    with original.reservations.kernel_lock(H / 'ROOT_RESUME_UNSTARTED_MUTEX'):
        gate = authority(original)
        snapshot = initial_snapshot(original)
        validate_initial(snapshot)
        guard = original.new_guard()
        guard.admission(additional=1, minimum_gib=5.9)
        attempts = H / 'ROOT_RESUME_UNSTARTED_ATTEMPTS'
        attempts.mkdir(exist_ok=True)
        attempt = attempts / ('attempt_' + uuid.uuid4().hex)
        attempt.mkdir()
        original.exclusive_start(attempt / 'START.json', dict(
            identity=original.identity(), resume_helper_sha256=sha(__file__),
            root_resume_gate_sha256=sha(H / 'ROOT_RESUME_UNSTARTED_GATE.json'),
            original_pair_bindings=gate['original_pair_bindings'],
            validated_zero_launch_snapshot=snapshot, automatic_fit_retry=False))
        results, pending, qualified = {}, list(ARMS), None
        try:
            for arm in ARMS:
                authority(original)
                assert_arm_unstarted(original, arm)
                # The original Launcher atomically reconciles/admit/reserves
                # and launches exact original --fit-arm at unchanged1.4GiB.
                scheduler = original.reservations.Launcher(
                    R / 'OWNED_START_RESERVATIONS', original.process_lookup,
                    lambda: (original.free(), guard.cpu_fn()),
                    original.identity())
                command = [sys.executable, '-X', 'utf8', '-B', str(H / 'run.py'),
                           '--fit-arm', arm, '--reservation-token', '{reservation_token}']
                opened = []

                def launch_fit(argv):
                    # Check again immediately before Popen, inside the owned
                    # reservation transaction; no preexisting files allowed.
                    if forbidden_arm_paths(arm):
                        raise ValueError('Arm state appeared during reservation')
                    log = (H / (arm + '.log')).open('x', encoding='utf-8')
                    opened.append(log)
                    return subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT,
                                            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
                try:
                    child, reservation = scheduler.launch(
                        command, H / 'PRIVATE' / arm / 'START.json', ORIGINAL_HELPER,
                        WRAPPER, launch_fit, budget=1.4)
                except BaseException:
                    for log in opened:
                        log.close()
                    raise
                pending.remove(arm)
                try:
                    original.write(H / (arm + '_RESERVATION.json'), reservation)
                    original.launch_receipt(child, reservation['cmdline'], H / (arm + '_LAUNCH.json'))
                finally:
                    # Even receipt failure cannot abandon/relaunch an owned fit.
                    code = child.wait()
                    for log in opened:
                        log.close()
                    results[arm] = dict(exit_code=code)
                if code != 0:
                    raise RuntimeError('Owned fit failure; no subsequent fit or retry')
            if pending or len(results) != 2 or any(v['exit_code'] != 0 for v in results.values()):
                raise ValueError('Both original fit workers must exit before cold')
            qualified = complete_pair(original, attempt, results, guard)
        except (original.resources.ResourceDeferred, original.reservations.Deferred) as error:
            original.write_failure_preserved(attempt, dict(
                status='RESOURCE_DEFERRED_NO_FIT_RETRY', error=repr(error),
                results=results, pending=pending, resources=guard.report()))
        except BaseException as error:
            original.write_failure_preserved(attempt, dict(
                status='FAILURE_PRESERVED_NO_FIT_RETRY', error=repr(error),
                results=results, pending=pending, resources=guard.report()))
            raise
        finally:
            # Original PAIR_START/PAIR_REPORT are never replaced or deleted.
            complete = not pending and len(results) == 2 and all(
                v['exit_code'] == 0 and v.get('cold_exit_code') == 0 for v in results.values())
            original.write(attempt / 'PAIR_REPORT.json', dict(
                status='COMPLETE_PAIRED_INTERNAL_ENGINEERING' if complete else 'INCOMPLETE_OR_DEFERRED_NO_FIT_RETRY',
                results=results, pending=pending, qualified_pair_counters=qualified,
                resources=guard.report(), identity=original.identity(),
                resume_helper_sha256=sha(__file__), original_pair_bindings=gate['original_pair_bindings'],
                automatic_fit_retry=False, outer_scored=False, official_gain_established=False))


def source_contract():
    """Pure mocked evidence/AST checks; no original module load or real IO writes."""
    identity = dict(pid=1, create_time=1., executable='python', cmdline=['run.py', '--pair'],
                    helper_sha256=ORIGINAL_HELPER, numeric_source_sha256=SOURCE,
                    source_sha256=WRAPPER, main_sha256=WRAPPER)
    valid = dict(pair_start=identity, parent_exited=True, forbidden_paths=[], arm_ledger_history=[],
                 pair_report=dict(status='INCOMPLETE_OR_DEFERRED_NO_RETRAIN', results={},
                                  pending=list(ARMS), persisted_fit_reports=[],
                                  qualified_pair_counters=None, identity=copy.deepcopy(identity)))
    checks = []
    validate_initial(valid)
    checks.append('exact_zero_launch_pair_accepted')
    cases = [('live_parent_rejected', ('parent_exited',), False),
             ('unknown_parent_rejected', ('parent_exited',), None),
             ('private_START_rejected', ('forbidden_paths',), ['PRIVATE/uniform/START.json']),
             ('existing_arm_launch_rejected', ('forbidden_paths',), ['uniform_LAUNCH.json']),
             ('existing_arm_log_rejected', ('forbidden_paths',), ['uniform.log']),
             ('historical_exited_arm_reservation_rejected', ('arm_ledger_history',), [{'state': 'EXIT_PROVEN'}]),
             ('historical_reserved_arm_rejected', ('arm_ledger_history',), [{'state': 'RESERVED'}]),
             ('partial_pending_rejected', ('pair_report', 'pending'), ['decorrelated']),
             ('prior_result_rejected', ('pair_report', 'results'), {'uniform': {'exit_code': 0}}),
             ('prior_fit_receipt_rejected', ('pair_report', 'persisted_fit_reports'), [{}]),
             ('prior_qualified_pair_rejected', ('pair_report', 'qualified_pair_counters'), {}),
             ('wrong_status_rejected', ('pair_report', 'status'), 'COMPLETE_PAIRED_INTERNAL_ENGINEERING'),
             ('original_helper_drift_rejected', ('pair_start', 'helper_sha256'), 'wrong'),
             ('original_process_identity_drift_rejected', ('pair_report', 'identity', 'create_time'), 2.)]
    for name, path, replacement in cases:
        candidate = copy.deepcopy(valid)
        container = candidate
        for key in path[:-1]:
            container = container[key]
        container[path[-1]] = replacement
        try:
            validate_initial(candidate)
        except ValueError:
            checks.append(name)
        else:
            raise AssertionError(name)
    # Authority contracts inject metadata only: never load the old helper,
    # touch a gate file or query a live process/resource observation.
    good_gate = dict(status='ROOT_APPROVED_EXACT_TWO_NEVER_LAUNCHED_ARMS',
                     resume_helper_sha256='bound', original_helper_sha256=ORIGINAL_HELPER,
                     arms=list(ARMS), automatic_fit_retry=False, resource_profile=copy.deepcopy(PROFILE),
                     original_pair_bindings={'PAIR_START.json': 'bound', 'PAIR_REPORT.json': 'bound'},
                     review_path='reviews/mock_resume.json', review_sha256='bound')
    class MockOriginal:
        def gate(self):
            return None
    saved_read, saved_sha = globals()['read'], globals()['sha']
    mock_review = {'resume_source_approved': True}
    candidate_gate = copy.deepcopy(good_gate)
    try:
        globals()['sha'] = lambda path: 'bound'
        globals()['read'] = lambda path: candidate_gate if pathlib.Path(path).name == 'ROOT_RESUME_UNSTARTED_GATE.json' else mock_review
        authority(MockOriginal())
        checks.append('exact_root_resume_authority_accepted')
        authority_cases = [('absent_root_status_rejected', ('status',), None),
                           ('resume_helper_hash_drift_rejected', ('resume_helper_sha256',), 'wrong'),
                           ('fit_retry_authority_rejected', ('automatic_fit_retry',), True),
                           ('lower_worker_budget_rejected', ('resource_profile', 'worker_budget_gib'), .7),
                           ('lower_preimport_threshold_rejected', ('resource_profile', 'preimport_minimum_gib'), 5.),
                           ('lower_runtime_reserve_rejected', ('resource_profile', 'runtime_reserve_gib'), 4.),
                           ('raised_cpu_cap_rejected', ('resource_profile', 'total_logical_core_cap'), 22),
                           ('wrong_seed_profile_rejected', ('resource_profile', 'seed'), 2026100301),
                           ('original_pair_hash_drift_rejected', ('original_pair_bindings', 'PAIR_REPORT.json'), 'wrong')]
        for name, path, replacement in authority_cases:
            candidate_gate = copy.deepcopy(good_gate)
            container = candidate_gate
            for key in path[:-1]:
                container = container[key]
            container[path[-1]] = replacement
            try:
                authority(MockOriginal())
            except ValueError:
                checks.append(name)
            else:
                raise AssertionError(name)
        candidate_gate = copy.deepcopy(good_gate)
        mock_review = {'resume_source_approved': False}
        try:
            authority(MockOriginal())
        except ValueError:
            checks.append('unapproved_resume_source_review_rejected')
        else:
            raise AssertionError('Unapproved review accepted')
    finally:
        globals()['read'], globals()['sha'] = saved_read, saved_sha
    text = pathlib.Path(__file__).read_text('utf-8')
    tree = ast.parse(text)
    imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]
    allowed = {'ast', 'copy', 'hashlib', 'importlib', 'json', 'pathlib', 'subprocess', 'sys', 'time', 'uuid'}
    if any(alias.name.split('.')[0] not in allowed for node in imports for alias in node.names):
        raise AssertionError('stdlib imports')
    checks.append('source_imports_stdlib_only')
    nodes = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    running = ast.get_source_segment(text, nodes['resume'])
    cold = ast.get_source_segment(text, nodes['complete_pair'])
    if running.index('code = child.wait()') >= running.index('qualified = complete_pair'):
        raise AssertionError('Fit exit before cold')
    checks.append('fit_children_wait_before_pair_qualification_and_cold')
    if cold.index('qualify_pair(stages)') >= cold.index("'--resume-cold'"):
        raise AssertionError('Pair counters before cold')
    checks.append('paired_counters_and_initial_weights_before_cold')
    if 'budget=1.4' not in running or 'minimum_gib=5.9' not in running or PROFILE != dict(
            worker_budget_gib=1.4, preimport_minimum_gib=5.9, runtime_reserve_gib=5.0,
            total_logical_core_cap=20, native_threads=1, interop_threads=1, seed=2026100309):
        raise AssertionError('Resource profile drift')
    checks.append('unchanged1p4_5p9_5_20_native1_interop1_seed_profile')
    if 'assert_arm_unstarted(original, arm)' not in running or 'kernel_lock' not in running:
        raise AssertionError('Exclusive zero-launch boundary')
    checks.append('controller_mutex_and_arm_state_check_before_launch')
    if 'fit_predict(' in running + cold or 'unlink(' in running + cold:
        raise AssertionError('No learner invocation/deletion')
    checks.append('only_original_child_modes_no_direct_fit_or_deletion')
    return dict(status='STDLIB_MOCK_AST_SOURCE_CONTRACTS_PASS_ZERO_ACTUAL',
                checks=checks, count=len(checks), resume_helper_sha256=sha(__file__),
                actual_fit_calls=0, official_target_decodes=0, numerical_imports=0,
                original_module_loads=0, model_loads=0, real_child_processes=0)


def main():
    if sys.argv[1:] == ['--source-contract']:
        print(json.dumps(source_contract(), indent=2))
        return
    if sys.argv[1:] != ['--resume']:
        raise SystemExit('Only --source-contract or root-authorized --resume; no default launch')
    if sha(H / 'run.py') != ORIGINAL_HELPER:
        raise ValueError('Frozen original helper drift')
    spec = importlib.util.spec_from_file_location('_stablex_original_unstarted_shell', H / 'run.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    resume(original)


if __name__ == '__main__':
    main()
