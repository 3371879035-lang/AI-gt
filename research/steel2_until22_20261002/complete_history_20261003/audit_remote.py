"""Read authenticated GitHub history without changing any checkout or index."""
from pathlib import Path
import importlib.util
import json
import hashlib
import base64
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
TRANSPORT = ROOT.parent / '20261002_until22' / 'git_transport_source.py'

def main():
    spec = importlib.util.spec_from_file_location('read_only_history_transport', TRANSPORT)
    t = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(t)
    t.TOKEN = t.credential()
    branch_list = ROOT / 'REMOTE_BRANCHES.json'
    branches = tuple(x['branch'] for x in json.loads(branch_list.read_text('utf-8'))) if branch_list.exists() else ('main', 'codex/massdream-v2', 'codex/steel2-until22-20261002')
    prior_path = ROOT / 'GITHUB_HISTORY_READ.json'
    prior = json.loads(prior_path.read_text('utf-8')) if prior_path.exists() else {'documents': []}
    blob_cache = {x['git_blob_sha']: {'text': x['text'], 'sha256': x['sha256']} for x in prior['documents']}
    inventories = []
    documents = []
    for branch in branches:
        ref = t.api('git/ref/heads/' + branch, missing_ok=True)
        if ref is None:
            inventories.append({'branch': branch, 'status': 'not_found'})
            continue
        commit = ref['object']['sha']
        tree = t.api('git/trees/' + commit + '?recursive=1')
        def relevant(entry):
            p = entry['path']
            low = p.lower()
            if entry['type'] != 'blob' or entry.get('size', 0) > 500_000:
                return False
            if any(x in low for x in ('official_score.json', 'official_receipt.json', 'matched_official_receipts.json', 'submitted_history_audit.json', 'submission_ledger.csv', 'receipts.md', 'official_feedback', 'official_result', 'release_index', 'version_index_20260928', 'deep_c238_official_receipt.json')):
                return True
            if low.endswith('final_20260930.md') or low.endswith('morning_20261001.md'):
                return True
            return False
        selected = [e for e in tree['tree'] if relevant(e)]
        inventories.append({'branch': branch, 'commit': commit, 'tree_truncated': tree.get('truncated', False), 'matched_paths': selected})
        def read(entry):
            if entry['sha'] in blob_cache:
                content = blob_cache[entry['sha']]['text']
                raw_sha = blob_cache[entry['sha']]['sha256']
            else:
                blob = t.api('git/blobs/' + entry['sha'])
                raw = base64.b64decode(blob['content'])
                content = raw.decode('utf-8-sig')
                raw_sha = hashlib.sha256(raw).hexdigest()
                blob_cache[entry['sha']] = {'text': content, 'sha256': raw_sha}
            return {'branch': branch, 'commit': commit, 'path': entry['path'], 'git_blob_sha': entry['sha'], 'sha256': raw_sha, 'text': content}
        with ThreadPoolExecutor(max_workers=4) as pool:
            for doc in pool.map(read, selected):
                documents.append(doc)
        print(json.dumps({'branch': branch, 'commit': commit, 'documents_read': len(selected)}, ensure_ascii=False))
    result = {'checked_at_utc': datetime.now(timezone.utc).isoformat(), 'read_only_remote': True, 'other_worktrees_modified': False, 'inventories': inventories, 'documents': documents}
    (ROOT / 'GITHUB_HISTORY_READ.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')

if __name__ == '__main__':
    main()
