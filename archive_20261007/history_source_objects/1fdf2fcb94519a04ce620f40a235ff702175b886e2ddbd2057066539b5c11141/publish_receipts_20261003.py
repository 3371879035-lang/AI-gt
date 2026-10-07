"""Publish small deployment sources and receipt aggregates on the owned branch."""
from pathlib import Path
import hashlib
import importlib.util
import json

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('receipt_publication', ROOT / 'publication.py')
publication = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publication)
transport = publication.transport
NAMES = (
    'export_requested_e235.py', 'deployment_scope.py', 'run_requested_e235.py',
    'export_requested_more.py', 'run_requested_more.py',
    'USER_REQUESTED_E235_DELIVERY.json', 'USER_REQUESTED_E235_DELIVERY.md',
    'USER_REQUESTED_CANDIDATES_INDEX.json', 'USER_REQUESTED_CANDIDATES.md',
    'OFFICIAL_RECEIPTS_20261003.json', 'OFFICIAL_RECEIPTS_20261003.md',
    'archive_official_receipts_20261003.py', 'publish_receipts_20261003.py',
    'TIME_AND_SEARCH_AUDIT_20261003.json', 'TIME_AND_SEARCH_AUDIT_20261003.md',
)

def collect():
    entries = []
    for name in NAMES:
        raw = (ROOT / name).read_bytes()
        if len(raw) > 200_000:
            raise RuntimeError('Unexpected large source/aggregate publication')
        entries.append(dict(path=transport.PREFIX + name, mode='100644',
                            type='blob', content=raw.decode('utf-8-sig')))
    manifest = dict(raw_rows_labels_predictions_models_published=False,
                    files=[dict(path=e['path'], sha256=hashlib.sha256(
                        e['content'].encode()).hexdigest()) for e in entries])
    (ROOT / 'RECEIPT_PUBLISH_MANIFEST_20261003.json').write_text(
        json.dumps(manifest, indent=2) + '\n', 'utf-8')
    return entries

transport.collect = collect
original_api = transport.api

def api(endpoint, payload=None, **kwargs):
    if endpoint == 'git/commits' and payload is not None:
        payload = dict(payload, message='Archive E235/E217 user-reported scores and frozen deployment sources')
    return original_api(endpoint, payload, **kwargs)

transport.api = api
if __name__ == '__main__':
    result = transport.publish(False)
    (ROOT / 'RECEIPT_PUBLISH_RESULT_20261003.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n', 'utf-8')
    print(json.dumps(result, ensure_ascii=False))
