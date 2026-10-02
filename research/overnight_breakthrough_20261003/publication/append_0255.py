"""Append explicitly allowed frozen V2 sources and compact public root reviews.

All Git writes use the existing isolated bare object store and a new isolated
index. No root checkout/index writes, force push, PR, or private artifact staging.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ROOT = Path('D:/AI+钢铁')
TASK = ROOT / 'research/overnight_breakthrough_20261003'
PUB = TASK / 'publication'
PREFIX = 'research/overnight_breakthrough_20261003/'
REMOTE = 'https://github.com/3371879035-lang/AI-gt.git'
BRANCH = 'codex/overnight-deep-20261003'
REF = 'refs/heads/' + BRANCH
INDEX = PUB / 'append_0255.index'
STAGED = PUB / 'append_0255_staged'
GENERATED = PUB / 'append_0255_generated'
MANIFEST = PUB / 'APPEND_0255_MANIFEST.json'
RECORD = PUB / 'APPEND_0255_RECORD.json'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def require(value, reason):
    if not value:
        raise ValueError(reason)


def git(args, bare=False, index=False, check=True):
    env = dict(os.environ, GIT_OPTIONAL_LOCKS='0', GIT_TERMINAL_PROMPT='0')
    if index:
        env['GIT_INDEX_FILE'] = str(INDEX)
    command = ['git'] + (['--git-dir', str(PUB / 'source.git')] if bare else []) + list(args)
    result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True,
                            text=True, encoding='utf-8', errors='strict')
    if check and result.returncode:
        raise RuntimeError('Git failed ' + repr(args[:3]) + ': ' + result.stderr[-3000:])
    return result


def root_state():
    gd = Path(git(['rev-parse', '--absolute-git-dir']).stdout.strip())
    # -z avoids Git quoting Chinese filenames before resolving their file hashes.
    names = set(git(['diff', '--name-only', '-z']).stdout.split('\0'))
    names |= set(git(['diff', '--cached', '--name-only', '-z']).stdout.split('\0'))
    names.discard('')
    return dict(head=git(['rev-parse', 'HEAD']).stdout.strip(),
                symbolic_head=git(['symbolic-ref', 'HEAD']).stdout.strip(),
                index_sha256=sha(gd / 'index'),
                tracked_dirty={n: sha(ROOT / n) if (ROOT / n).is_file() else None
                               for n in sorted(names)})


def actual_remote():
    lines = git(['ls-remote', '--heads', REMOTE, REF]).stdout.splitlines()
    require(len(lines) == 1, 'Required actual remote branch missing or ambiguous')
    value, ref = lines[0].split()
    require(ref == REF and re.fullmatch('[0-9a-f]{40}', value), 'Malformed remote ref')
    return value


def selected(source, names):
    value = read(source)
    require(value.get('root_scientific_review_completed') is True,
            'Root review is not scientifically closed: ' + source.name)
    require(all(name in value for name in names), 'Root review schema changed')
    return dict(schema='compact_public_root_review_v1',
                source_review_sha256=sha(source),
                metric_scope='Repeated local development folds; not official score feedback',
                **{name: value[name] for name in names})


def scan_public(value):
    # JSON is constructed by an explicit key allowlist, then checked recursively.
    forbidden = {'query_ids', 'fit_ids', 'row_ids', 'normalized_loss',
                 'absolute_error', 'prediction', 'predictions', 'weights',
                 'parameters', 'tensors', 'coefs', 'knots', 'directions',
                 'checkpoint_path', 'parent_checkpoint', 'fit_x', 'fit_y',
                 'selection_y', 'outer_y'}
    if isinstance(value, dict):
        require(not (set(value) & forbidden), 'Forbidden private JSON field')
        for child in value.values():
            scan_public(child)
    elif isinstance(value, list):
        require(len(value) <= 64, 'Potential row-level or oversized public array')
        for child in value:
            scan_public(child)
    elif isinstance(value, str):
        require(not re.search(r'(?:[CD]:[\\/])', value), 'Local runtime path in public aggregate')
    elif value is not None:
        require(isinstance(value, (bool, int, float)), 'Unsupported public scalar')


def prepare():
    require(not MANIFEST.exists() and not RECORD.exists(), 'Append already prepared or recorded')
    previous = read(PUB / 'REMOTE_RECORD.json')
    require(previous['remote_verified'] and previous['branch'] == BRANCH,
            'Previous verified publication required')
    old_manifest = read(PUB / 'MANIFEST.json')
    require(previous['white_manifest_sha256'] == sha(PUB / 'MANIFEST.json'),
            'Original fixed manifest changed')
    old_paths = {item['repo_path'] for item in old_manifest['files']}
    remote = actual_remote()
    session = read(TASK / 'orchestration/deep_v2_run/SESSION.json')
    gate_source = TASK / 'orchestration_v2/ENGINEERING_GATE.json'
    gate = read(gate_source)
    startup_source = TASK / 'orchestration_v2/STARTUP_VERIFIED.json'
    startup = read(startup_source)
    require(gate['passed'] and gate['base_sources_unchanged'], 'V2 real engineering gates')
    require(startup['driver_identity_exact'] and startup['worker_count_verified'] == 4,
            'Actual source-bound startup gate')
    require(not startup['GPU_used'] and not startup['outer_or_official_reward_used'],
            'V2 authorization/feedback boundary')
    require(gate['source_hashes'] == session['v2_sources'], 'V2 source identity binding')
    bindings = {Path(row['path']).name: row['sha256'] for row in startup['source_bindings']}
    mappings = []
    for name, digest in session['v2_sources'].items():
        path = Path(session['v2_snapshot']) / name
        require(sha(path) == digest == bindings[name], 'Frozen V2 source changed: ' + name)
        mappings.append((path, 'orchestration_v2/' + name, 'frozen_source'))
    for name, digest in session['base_sources'].items():
        require(sha(Path(session['base_snapshot']) / name) == digest == bindings[name],
                'Existing frozen base source changed: ' + name)
    # The preparation script is code only; it provides the actual engineering gate
    # and source-bound run preparation rather than publishing private SESSION/STATE.
    mappings.append((TASK / 'orchestration_v2/prepare_v2.py',
                     'orchestration_v2/prepare_v2.py', 'source'))
    mappings.append((Path(__file__), 'publication/append_0255.py', 'source'))
    public_gate = {name: gate[name] for name in
                   ('passed', 'checks', 'old_segments_repeated', 'test_optimizer_updates_total',
                    'source_hashes', 'base_sources_unchanged', 'no_GPU', 'outer_or_official_used')}
    public_gate.update(schema='source_bound_V2_engineering_gate_v1',
                       source_gate_sha256=sha(gate_source),
                       research_scope='Engineering validity; no claimed generalization gain')
    public_startup = {name: startup[name] for name in
                      ('at_UTC', 'status', 'driver_identity_exact', 'worker_count_verified',
                       'old_actual_segments_repeated', 'model_loss_lr_seed_width_unchanged',
                       'initial_completed_steps', 'first_target_steps',
                       'outer_or_official_reward_used', 'source_sessions_forbid_outer',
                       'conditional_CI_not_independent_training_noise', 'GPU_used')}
    public_startup.update(schema='compact_source_bound_startup_v1',
                          source_startup_sha256=sha(startup_source),
                          v2_source_hashes=session['v2_sources'],
                          base_source_hashes=session['base_sources'],
                          maximum_new_segments=session['maximum_new_segments'],
                          maximum_steps=session['maximum_steps'],
                          deadline_UTC=session['deadline_iso'],
                          one_thread_per_worker=True,
                          status_scope='Source-bound startup receipt; not a current live process claim',
                          confidence_scope=session['confidence_scope'],
                          full_DreamRSI_RRSI_replication=False)
    reviews = {
        'PUBLIC_V2_ENGINEERING_GATE.json': public_gate,
        'PUBLIC_V2_STARTUP_RECORD.json': public_startup,
        'PUBLIC_MATCHED_C063_ROOT_REVIEW.json': selected(
            TASK / 'baseline_recovery/matched_control/ROOT_CURVE_INTERPRETATION.json',
            ('at', 'root_scientific_review_completed', 'actual_completed_jobs', 'teacher_jobs',
             'inner_heads', 'blind_heads', 'audit_receipt_sha256', 'supplement_sha256',
             'source_report_sha256', 'mean_outer_delta_vs_actual_W07',
             'mean_outer_delta_vs_actual_T2', 'findings', 'complete_858_protocol_reproduced',
             'official_package_byteexact', 'no_optimization_trajectories_rebuilt',
             'learning_path_labels_isolated', 'development_folds_reused', 'historical_recipe_reused',
             'outer_reward', 'original_confirmation_used', 'official_score_gain_claimed',
             'new_candidate_promoted', 'duplicate_training_trials', 'next_action')),
        'PUBLIC_HISTORY_RFR_ROOT_REVIEW.json': selected(
            TASK / 'history_mechanism/ROOT_CURVE_INTERPRETATION.json',
            ('at', 'root_scientific_review_completed', 'actual_jobs', 'actual_inner',
             'actual_blind_outer', 'training_failures', 'audit_receipt_sha256', 'outer_review_sha256',
             'full_trajectory_rebuilds', 'all_trajectories_rebuilt',
             'audit_representatives_chosen_after_aggregate', 'blind_scientific_preregistration',
             'means_vs_same_fold_actual_strong', 'root_reads', 'findings', 'decision',
             'no_seed_or_ridge_sweep', 'outer_not_controller_reward', 'development_folds_reused',
             'original_confirmation_used', 'official_gain_claimed')),
        'PUBLIC_CROSSFIT_RFR_ROOT_REVIEW.json': selected(
            TASK / 'history_crossfit_repair/ROOT_CURVE_INTERPRETATION.json',
            ('at', 'root_scientific_review_completed', 'actual_unique_jobs',
             'all_source_hashes_saved_inference_and_metrics_audited',
             'full_inner_64_trajectory_rebuilds', 'all_trajectories_rebuilt',
             'report_sha256', 'audit_sha256', 'matched_outer_aggregates',
             'actual_cross_minus_legacy', 'findings', 'candidate_promoted', 'new_competition_export',
             'decision', 'development_folds_reused', 'outer_controller_reward',
             'official_score_used_for_fit', 'original_confirmation_used', 'complete_old_trials_repeated')),
        'PUBLIC_DEEP_FIRST180_BLIND_ROOT_REVIEW.json': selected(
            TASK / 'deep_transformer/blind_first180/ROOT_CURVE_INTERPRETATION.json',
            ('at', 'root_scientific_review_completed', 'actual_blind_jobs',
             'own_inner_graph_and_checkpoint_frozen_before_outer_truth', 'gate_sha256',
             'outer_review_sha256', 'root_saved_inference_forward_exact',
             'mean_delta_vs_historical_own_inner_strong', 'findings', 'candidate_promoted',
             'new_ZIP', 'all_training_trajectories_rebuilt', 'development_folds_reused',
             'original_confirmation_used', 'official_gain_claimed', 'outer_reward')),
    }
    progress_source = TASK / 'ROOT_DEEP_PROGRESS_REVIEW.json'
    progress = read(progress_source)
    reviews['PUBLIC_DEEP_FIRST180_PROGRESS_REVIEW.json'] = dict(
        schema='compact_actual_first180_progress_v1', source_review_sha256=sha(progress_source),
        at=progress['at'], completed_segments=progress['completed_segments'],
        actual_family_count=len(progress['rows']), interpretation=progress['interpretation'],
        no_outer_reward=progress['no_outer_reward'],
        original_confirmation_used=progress['original_confirmation_used'],
        official_gain_claimed=progress['official_gain_claimed'],
        complete_submission_ready=progress['complete_submission_ready'],
        development_folds_reused=progress['development_folds_reused'],
        noise_scope=progress['noise_scope'],
        status_scope='Historical first180 review; original phase completed. Separate V2 startup receipt binds the new continuation.',
        original_active_flag_not_republished_as_current=True)
    for name, value in reviews.items():
        scan_public(value)
        path = GENERATED / name
        write(path, value)
        mappings.append((path, 'public_reviews/' + name, 'explicit_key_scalar_aggregate'))
    entries = []
    for source, relative, kind in mappings:
        target = PREFIX + relative
        require(target not in old_paths, 'Do not repeat an unchanged previously published path')
        require(source.suffix in ('.py', '.json') and source.stat().st_size < 80000,
                'Public source/aggregate format or size invalid')
        text = source.read_text(encoding='utf-8-sig')
        require(not re.search(r'ghp_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9]{24,}|-----BEGIN (?:RSA|OPENSSH) PRIVATE KEY-----', text),
                'Credential-like payload rejected')
        if source.suffix == '.py':
            compile(text, str(source), 'exec')  # Parse only; never execute training code.
        destination = STAGED / target
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        entries.append(dict(repo_path=target, sha256=sha(destination),
                            bytes=destination.stat().st_size, kind=kind))
    manifest = dict(schema='fixed_explicit_public_append_0255_v1', branch=BRANCH,
                    actual_remote_at_prepare=remote, previous_verified_commit=previous['commit'],
                    created_epoch=time.time(), files=entries,
                    old_manifest_unchanged_sha256=sha(PUB / 'MANIFEST.json'),
                    scope='Frozen source plus compact engineering and root aggregate reviews only',
                    excluded=['per-row losses/IDs', 'FIT packets', 'data/labels', 'models/checkpoints',
                              'teacher weights', 'fitted parameters', 'predictions', 'CSV/ZIP',
                              'full private C063 audit', 'runtime SESSION/STATE'],
                    force_push=False, PR_created=False, root_index_staging=False)
    write(MANIFEST, manifest)
    write(STAGED / (PREFIX + 'APPEND_0255_PUBLIC_MANIFEST.json'), manifest)
    write(PUB / 'APPEND_0255_ROOT_STATE_BEFORE.json', root_state())
    print(json.dumps(dict(prepared=True, files=len(entries) + 1,
                          actual_remote=remote), ensure_ascii=False))


def publish():
    require(not RECORD.exists(), 'Append receipt already exists; never repeat publication')
    manifest = read(MANIFEST)
    entries = manifest['files']
    expected = {entry['repo_path'] for entry in entries}
    public_manifest = PREFIX + 'APPEND_0255_PUBLIC_MANIFEST.json'
    expected.add(public_manifest)
    for entry in entries:
        require(sha(STAGED / entry['repo_path']) == entry['sha256'], 'Fixed payload changed')
    require(sha(PUB / 'MANIFEST.json') == manifest['old_manifest_unchanged_sha256'],
            'Original manifest changed')
    before = read(PUB / 'APPEND_0255_ROOT_STATE_BEFORE.json')
    require(root_state() == before, 'Root changed since preparation; stop before push')
    require((PUB / 'source.git').is_dir(), 'Reuse existing bare store')
    require(git(['remote', 'get-url', 'origin'], bare=True).stdout.strip() == REMOTE,
            'Unexpected isolated remote')
    message = PUB / 'APPEND_0255_COMMIT_MESSAGE.txt'
    message.write_text('Repair checkpoint-gain allocation and record actual overnight reviews\n\n'
                       'Append frozen V2 source and compact, source-bound engineering/root aggregates. '
                       'No private data, losses, weights, predictions or submission packages.\n',
                       encoding='utf-8')
    for attempt in range(3):
        base = actual_remote()
        git(['fetch', '--depth=1', 'origin', REF], bare=True)
        if git(['rev-parse', 'FETCH_HEAD'], bare=True).stdout.strip() != base:
            continue
        git(['read-tree', base], bare=True, index=True)
        for path in sorted(expected):
            blob = git(['hash-object', '-w', str(STAGED / path)], bare=True).stdout.strip()
            git(['update-index', '--add', '--cacheinfo', '100644,' + blob + ',' + path],
                bare=True, index=True)
        tree = git(['write-tree'], bare=True, index=True).stdout.strip()
        commit = git(['commit-tree', tree, '-p', base, '-F', str(message)], bare=True).stdout.strip()
        changed = set(git(['diff-tree', '--no-commit-id', '--name-only', '-r', '-z', base, commit],
                          bare=True).stdout.split('\0')) - {''}
        require(changed and changed <= expected, 'Unexpected append tree changes')
        require(all(path.startswith(PREFIX) for path in changed), 'Task prefix escape')
        require(root_state() == before, 'Root state changed before push')
        if actual_remote() != base:
            continue
        push = git(['push', 'origin', commit + ':' + REF], bare=True, check=False)
        if push.returncode:
            write(PUB / ('APPEND_0255_ATTEMPT_' + str(attempt) + '.json'),
                  dict(base=base, commit=commit, returncode=push.returncode,
                       stderr=push.stderr[-3000:]))
            continue
        # Two independent remote checks plus fetched object verification.
        remote_first = actual_remote()
        require(remote_first == commit, 'First remote verification mismatch')
        git(['fetch', '--depth=1', 'origin', REF], bare=True)
        remote_fetch = git(['rev-parse', 'FETCH_HEAD'], bare=True).stdout.strip()
        remote_second = actual_remote()
        require(remote_fetch == remote_second == commit, 'Second remote/fetch verification mismatch')
        # A --depth=1 fetch may mark the tip shallow. Inspect the actual commit
        # object's parent header rather than ancestry revision traversal.
        parents = [line[7:] for line in git(['cat-file', '-p', commit], bare=True).stdout.splitlines()
                   if line.startswith('parent ')]
        require(parents == [base], 'Appended commit parent is not actual previous remote')
        # Blob object identity includes the bytes of every explicitly staged file.
        for path in expected:
            local_blob = git(['hash-object', str(STAGED / path)], bare=True).stdout.strip()
            remote_blob = git(['rev-parse', commit + ':' + path], bare=True).stdout.strip()
            require(local_blob == remote_blob, 'Remote committed blob changed: ' + path)
        after = root_state()
        write(PUB / 'APPEND_0255_ROOT_STATE_AFTER.json', after)
        require(after == before, 'Root HEAD/index/tracked dirty state changed')
        require(sha(PUB / 'MANIFEST.json') == manifest['old_manifest_unchanged_sha256'],
                'Original publication manifest changed')
        record = dict(remote_verified=True, remote_double_verified=True,
                      remote=REMOTE, branch=BRANCH, commit=commit, parent=base,
                      remote_first=remote_first, remote_second=remote_second,
                      remote_fetch=remote_fetch, git_tree_sha=tree,
                      committed_paths=sorted(changed), unchanged_expected_paths=sorted(expected - changed),
                      all_whitelist_remote_blobs_verified=True,
                      append_manifest_sha256=sha(MANIFEST),
                      previous_publication_manifest_preserved=True,
                      root_head_index_tracked_dirty_preserved=True,
                      root_state_before_sha256=sha(PUB / 'APPEND_0255_ROOT_STATE_BEFORE.json'),
                      root_state_after_sha256=sha(PUB / 'APPEND_0255_ROOT_STATE_AFTER.json'),
                      source_only_and_compact_aggregate=True, private_artifacts_published=False,
                      training_sources_modified=False, training_started_by_publisher=False,
                      force_push=False, PR_created=False, published_epoch=time.time(),
                      links=dict(branch='https://github.com/3371879035-lang/AI-gt/tree/' + BRANCH,
                                 commit='https://github.com/3371879035-lang/AI-gt/commit/' + commit,
                                 manifest='https://github.com/3371879035-lang/AI-gt/blob/' + commit + '/' + public_manifest))
        write(RECORD, record)
        print(json.dumps(dict(remote_double_verified=True, commit=commit, parent=base,
                              changed_files=len(changed), root_preserved=True), ensure_ascii=False))
        return
    raise RuntimeError('No append completed within bounded actual-remote attempts')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=['prepare', 'publish'])
    args = parser.parse_args()
    try:
        globals()[args.command]()
    except Exception as error:
        write(PUB / 'APPEND_0255_FAILED.json',
              dict(command=args.command, reason=str(error), epoch=time.time(),
                   success_claimed=False, training_started=False))
        raise
