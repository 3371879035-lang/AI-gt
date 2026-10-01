"""Append the measured TabPFN assessment without changing the main checkout."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
BRANCH = 'codex/aggressive-origin-20261002'
RECORD = ROOT / 'GITHUB_ASSESSMENT_RECORD.json'


def git(*args, env=None, raw_input=None):
    result = subprocess.run(['git', *args], cwd=REPO, env=env,
                            input=raw_input, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, timeout=90)
    if result.returncode:
        raise RuntimeError(result.stderr.decode('utf-8', errors='replace'))
    return result.stdout.decode('utf-8').strip()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def remote():
    result = git('ls-remote', '--heads', 'origin', 'refs/heads/' + BRANCH)
    if not result:
        raise RuntimeError('Expected publication branch is missing')
    return result.split()[0]


def main():
    if RECORD.exists():
        record = read(RECORD)
        tip = remote()
        if tip != record['commit']:
            raise RuntimeError('Existing publication record differs from remote; inspect before retrying')
        print(json.dumps(record, ensure_ascii=False))
        return
    parent = remote()
    git('cat-file', '-e', parent + '^{commit}')
    summary_path = REPO / 'research/context_dream_20261001/SUMMARY.json'
    joint_path = REPO / 'research/evening_dream_20261001/JOINT_ROW_OUTER_REVIEW.json'
    t2_path = REPO / 'research/self_dream_t2_validation_20261001/REPORT.json'
    summary, joint, t2 = read(summary_path), read(joint_path), read(t2_path)
    lookup = {item['id']: item for item in summary['results']}
    actual = {}
    for path in (summary_path.parent / 'results').glob('R0*/RESULT.json'):
        result = read(path)
        actual[str(path.relative_to(REPO).as_posix())] = sha(path)
    if len(actual) != summary['fold_evaluations']:
        raise ValueError('Completed result count differs from the assessed summary')
    evidence = [summary_path, summary_path.parent / 'REPORT.txt',
                summary_path.parent / 'context_model.py', joint_path, t2_path,
                ROOT / 'FINAL_REVIEW.json', ROOT / 'FINAL_REPORT.md']
    for path in evidence:
        relative = path.relative_to(REPO).as_posix()
        local_blob = git('hash-object', '--path=' + relative, '--stdin',
                         raw_input=path.read_bytes())
        if git('rev-parse', parent + ':' + relative) != local_blob:
            raise ValueError('Unpublished evidence change: ' + relative)
    assessment = {
        'status': 'measured_architecture_borrowing_no_clear_incremental_advantage',
        'created_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_commit': parent,
        'official_tabpfn_weights_used': False,
        'official_tabpfn_effect_on_this_task_measured': False,
        'local_only': True,
        'reused_development_folds': True,
        'official_score_used_as_fit_or_selection_reward': False,
        'decision_rounds': summary['decision_rounds'],
        'configurations_including_controls': summary['configurations_including_controls'],
        'fold_evaluations': summary['fold_evaluations'],
        'failures': summary['failures'],
        'context_mean_delta_vs_matched_T2': {
            name: lookup[name]['mean_delta']
            for name in ('ICL_Global', 'ICL_Retrieval', 'MLP_Control', 'ConditionalGlobal')
        },
        'global_context_minus_MLP': lookup['ICL_Global']['mean_delta'] - lookup['MLP_Control']['mean_delta'],
        'retrieved_context_minus_MLP': lookup['ICL_Retrieval']['mean_delta'] - lookup['MLP_Control']['mean_delta'],
        'joint_context_outer_mean_deltas': joint['mean_deltas'],
        'six_joint_context_historical_controls_byte_exact': joint['six_historical_controls_byte_exact'],
        'separate_T2_expert_residual_mean_delta': t2['mean_delta_total_vs_matched_T2'],
        'evidence': [{'path': path.relative_to(REPO).as_posix(), 'sha256': sha(path)} for path in evidence],
        'private_result_files_audited_count': len(actual),
        'published_scope': 'assessment prose, aggregate measurements and publisher source; no row data, weights or predictions',
    }
    aggregate = ROOT / 'TABPFN_ASSESSMENT_20261002.json'
    write(aggregate, assessment)
    files = [ROOT / 'TABPFN_ASSESSMENT_20261002.md', aggregate, Path(__file__).resolve()]
    names = [path.relative_to(REPO).as_posix() for path in files]
    assessment['publication_files'] = names
    write(aggregate, assessment)
    head = git('rev-parse', 'HEAD')
    branch = git('branch', '--show-current')
    dirty = git('status', '--porcelain', '-uno')
    staged = git('diff', '--cached', '--name-status')
    index = Path(git('rev-parse', '--git-path', 'index'))
    if not index.is_absolute():
        index = REPO / index
    index_hash = sha(index)
    fd, temp = tempfile.mkstemp(prefix='tabpfn-assessment-index-', dir=ROOT)
    os.close(fd)
    temp_path = Path(temp)
    temp_path.unlink()
    spec = Path(temp + '.paths')
    env = dict(os.environ, GIT_INDEX_FILE=temp, GIT_LITERAL_PATHSPECS='1')
    try:
        git('read-tree', parent, env=env)
        spec.write_bytes(b'\0'.join(name.encode('utf-8') for name in names) + b'\0')
        git('add', '--pathspec-from-file=' + str(spec), '--pathspec-file-nul', env=env)
        tree = git('write-tree', env=env)
        changed = set(git('diff-tree', '--no-commit-id', '--name-only', '-r', parent, tree).splitlines())
        if not changed or not changed <= set(names):
            raise ValueError('Unexpected commit scope')
        message = ('Document measured TabPFN-inspired context-learning value\n\n'
                   'Separate small MLP-relative context gains from matched T2 and stronger paired-mean controls. '
                   'Record 30 completed fold evaluations, reused-fold limitations, and independent joint-kernel provenance. '
                   'Keep official scores out of fit and selection; publish only aggregate evidence and source.\n')
        commit = git('commit-tree', tree, '-p', parent, raw_input=message.encode('utf-8'))
        write(ROOT / 'ASSESSMENT_PUSH_PENDING.json', {'branch': BRANCH, 'parent': parent, 'commit': commit, 'files': names})
        git('push', 'origin', commit + ':refs/heads/' + BRANCH)
        if remote() != commit:
            raise RuntimeError('Remote commit verification failed')
        local_ref = git('rev-parse', 'refs/heads/' + BRANCH)
        git('update-ref', 'refs/heads/' + BRANCH, commit, local_ref)
        preserved = (git('rev-parse', 'HEAD') == head and git('branch', '--show-current') == branch
                     and sha(index) == index_hash and git('status', '--porcelain', '-uno') == dirty
                     and git('diff', '--cached', '--name-status') == staged)
        if not preserved:
            raise RuntimeError('Main checkout changed: inspect without restoring')
        record = {'branch': BRANCH, 'parent': parent, 'commit': commit,
                  'remote_verified': True, 'main_HEAD_index_tracked_dirt_preserved': True,
                  'files': names, 'source_and_aggregate_only': True}
        write(RECORD, record)
        print(json.dumps(record, ensure_ascii=False))
    finally:
        temp_path.unlink(missing_ok=True)
        spec.unlink(missing_ok=True)


if __name__ == '__main__':
    main()
