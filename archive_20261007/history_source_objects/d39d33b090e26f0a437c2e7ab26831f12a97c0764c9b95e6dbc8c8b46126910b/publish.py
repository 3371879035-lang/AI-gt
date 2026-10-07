"""Publish only this isolated source and aggregate evidence, never raw rows.

GitHub Git-data API uses a new tree based on the current parent commit. No
other worktree, index, branch, or working file is modified. Credentials remain
in memory and are never printed or written to disk.
"""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import base64
import hashlib
import json
import os
import subprocess
from urllib.request import Request, urlopen
from urllib.error import HTTPError

ROOT = Path(__file__).resolve().parent
REPO = '3371879035-lang/AI-gt'
BRANCH = 'codex/steel2-20261001'
PREFIX = 'research/steel2_20261001/'
TOKEN = None


def credential():
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='never')
    result = subprocess.run(['git', 'credential', 'fill'],
                            input='protocol=https\nhost=github.com\n\n',
                            text=True, capture_output=True, env=env, timeout=30)
    values = dict(line.split('=', 1) for line in result.stdout.splitlines() if '=' in line)
    if result.returncode or not values.get('password'):
        raise RuntimeError('Authenticated GitHub credential unavailable; no other directory modified')
    return 'Basic ' + base64.b64encode((values.get('username', 'git') + ':' + values['password']).encode()).decode()


def api(endpoint, payload=None, method=None, missing_ok=False):
    request = Request('https://api.github.com/repos/' + REPO + '/' + endpoint,
                      data=None if payload is None else json.dumps(payload).encode(),
                      method=method or ('GET' if payload is None else 'POST'),
                      headers={'Authorization': TOKEN, 'Accept': 'application/vnd.github+json',
                               'Content-Type': 'application/json', 'User-Agent': 'Codex-isolated-steel2',
                               'X-GitHub-Api-Version': '2022-11-28'})
    try:
        with urlopen(request, timeout=30) as response:
            return json.load(response)
    except HTTPError as error:
        if error.code == 404 and missing_ok:
            return None
        raise RuntimeError('GitHub request failed with HTTP ' + str(error.code)) from None


def collect():
    paths = list(ROOT.glob('*.py')) + list((ROOT / 'tests').glob('*.py'))
    paths += list((ROOT / 'proposals').glob('*.json'))
    paths += list((ROOT / 'snapshots').rglob('*.py'))
    paths += list((ROOT / 'parent_engine').rglob('*.py'))
    # Only source manifests and fixed hyperparameter recipes; no caches or fitted files.
    paths += list((ROOT / 'parent_engine').rglob('*.json'))
    paths += [p for p in (ROOT / 'snapshots').rglob('*.json') if 'parent_engine' in p.parts]
    for name in ('B18_FUNCTION_MIXTURE_FEEDBACK_REVIEW.json', 'B19_CAPACITY_MATCHED_PREPARATION_REVIEW.json',
                 'B20_PARTIAL_LAD_FEEDBACK_REVIEW.json', 'B20_ATTENTION_PC_FEEDBACK_REVIEW.json',
                 'B21_FINAL_ONLY_CONTROL_REVIEW.json', 'B21_ANYTIME_ALIGNMENT_FEEDBACK_REVIEW.json',
                 'B22_TANGENT_FEEDBACK_REVIEW.json', 'B23_TARGET_SCORE_FEEDBACK_REVIEW.json',
                 'TANGENT_PORTABILITY_REVIEW.json', 'DELIVERY_CHECKPOINT_DRAFT.md',
                 'DELIVERY_VERIFICATION.json', 'MODEL_SUMMARY.json',
                 'POSTHOC_EQUAL_BLEND_REVIEW.json', 'RECOMMENDED_FIVE_INDEX.json',
                 'C063_OFFICIAL_RECEIPT_20261002.json', 'STRUCTURAL_RESET_20261002.md'):
        if (ROOT / name).is_file(): paths.append(ROOT / name)
    for name in ('SUPERVISOR.txt', 'SETTINGS.json', 'FIRST_FEEDBACK_REVIEW.json', 'B03_FEEDBACK_REVIEW.json', 'B04_FEEDBACK_REVIEW.json', 'B05_FEEDBACK_REVIEW.json', 'B06_FEEDBACK_REVIEW.json', 'B07_FEEDBACK_REVIEW.json', 'B08_PARENT_PREPARATION_REVIEW.json', 'B09_FEEDBACK_REVIEW.json', 'B10_FEEDBACK_REVIEW.json', 'B11_FUNCTIONAL_REPRESENTATION_REVIEW.json', 'B12_FEEDBACK_REVIEW.json', 'B13_INITIAL_FEEDBACK_REVIEW.json', 'B14_CONFIRMATION_PREPARATION_REVIEW.json', 'SCHEDULER_CONFIRMATION_REPAIR.json', 'CONFIRMATION_FREEZE_1900.json', 'USER_TIME_OVERRIDE.json', 'RESUMED_CONFIRMATION_REVIEW.json', 'DATA_ARCHIVE_MATCH_20261001.json', 'B15_COMPOSITION_FEEDBACK_REVIEW.json', 'B16_BRIDGE_FEEDBACK_REVIEW.json', 'B17_SHARPNESS_FEEDBACK_REVIEW.json', 'CHECKPOINT_DRAIN_RELOAD.json', 'CURRENT_STATE.md', 'CLOSEOUT_DRAFT.md', 'RESEARCH_LEDGER.jsonl', 'PARENT_ENGINE_IMPORT.json',
                 'LOCAL_SUMMARY.json', 'SUPERVISOR_STATE.json', 'exploration_feedback.json',
                 'deployed_policy.json', 'policy_history.jsonl', 'FINAL_REPORT.md', 'FINAL_STATE.json',
                 'PROGRESS.md', 'NEXT_HYPOTHESES.md', 'RUNTIME_RECOVERY.json', 'TEST_REPORT.json'):
        if (ROOT / name).is_file(): paths.append(ROOT / name)
    paths.append(ROOT.parent.parent / 'README.md')
    entries = []
    for path in sorted(set(paths)):
        relative = 'README.md' if path.name == 'README.md' else path.relative_to(ROOT).as_posix()
        raw = path.read_bytes()
        if len(raw) > 2_000_000: raise ValueError('Evidence unexpectedly large')
        entries.append({'path': PREFIX + relative, 'mode': '100644', 'type': 'blob', 'content': raw.decode('utf-8-sig')})
    manifest = {'scope': 'isolated source and aggregate metrics only', 'raw_rows_published': False,
                'branch': BRANCH, 'files': [{'path': e['path'], 'sha256': hashlib.sha256(e['content'].encode()).hexdigest()} for e in entries]}
    (ROOT / 'PUBLISH_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n', 'utf-8')
    return entries


def publish(dry_run=False):
    global TOKEN
    entries = collect()
    if dry_run:
        return {'status': 'validated_whitelist_only', 'file_count': len(entries), 'network_used': False}
    TOKEN = credential()
    state_path = ROOT / 'PUBLISH_STATE.json'
    state = json.loads(state_path.read_text('utf-8')) if state_path.exists() else {}
    ref = api('git/ref/heads/' + BRANCH, missing_ok=True)
    if ref and ref['object']['sha'] != state.get('commit'):
        raise RuntimeError('Existing branch was not created by this isolated session; refusing to overwrite it')
    parent = ref['object']['sha'] if ref else api('git/ref/heads/main')['object']['sha']
    parent_commit = api('git/commits/' + parent)
    tree = api('git/trees', {'base_tree': parent_commit['tree']['sha'], 'tree': entries})
    if tree['sha'] == parent_commit['tree']['sha']:
        return {'status': 'unchanged', 'commit': parent, 'branch': BRANCH}
    commit = api('git/commits', {'message': 'Isolated steel2 structural research: source and aggregate local evidence',
                               'tree': tree['sha'], 'parents': [parent]})
    if ref:
        current = api('git/ref/heads/' + BRANCH)['object']['sha']
        if current != parent: raise RuntimeError('Remote changed during publication; refusing to overwrite')
        api('git/refs/heads/' + BRANCH, {'sha': commit['sha'], 'force': False}, method='PATCH')
    else:
        api('git/refs', {'ref': 'refs/heads/' + BRANCH, 'sha': commit['sha']})
    verified = api('git/ref/heads/' + BRANCH)['object']['sha']
    if verified != commit['sha']: raise RuntimeError('Publication verification failed')
    result = {'status': 'published', 'commit': verified, 'branch': BRANCH,
              'file_count': len(entries), 'time': datetime.now(timezone.utc).isoformat(),
              'raw_rows_published': False, 'other_worktrees_modified': False}
    state_path.write_text(json.dumps(result, indent=2) + '\n', 'utf-8')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--dry-run', action='store_true')
    print(json.dumps(publish(parser.parse_args().dry_run), ensure_ascii=False))
