"""Publish new read-only diagnostic code and aggregate evidence, no row data."""
from pathlib import Path
import importlib.util
import hashlib
import json

ROOT = Path(__file__).resolve().parent
PRIOR = ROOT.parent / '20261002_until22'
spec = importlib.util.spec_from_file_location('prior_owned_publication', PRIOR / 'publication.py')
publication = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publication)
transport = publication.transport
prefix = transport.PREFIX + 'root_cause_20261003/'
names = ('analyze_history.py', 'ROOT_CAUSE_REPORT.md', 'LOCAL_COMPLEMENTARITY_AUDIT.json',
         'TRAINING_DEPTH_EXAMPLES.json', 'GPU_RUNTIME_AUDIT.json', 'publish_analysis.py',
         'SUBMITTED_HISTORY_AUDIT.json', 'OFFICIAL_FEEDBACK_BOUNDARY.md',
         'analyze_range_signal.py', 'RANGE_SIGNAL_DIAGNOSTIC.json')

def collect():
    entries = []
    for name in names:
        content = (ROOT / name).read_text('utf-8-sig')
        if len(content) > 100_000:
            raise RuntimeError('Unexpectedly large aggregate/source file')
        entries.append(dict(path=prefix + name, mode='100644', type='blob', content=content))
    manifest = dict(raw_rows_predictions_labels_weights_published=False,
                    other_ai_directories_modified=False,
                    entries=[dict(path=e['path'], sha256=hashlib.sha256(e['content'].encode()).hexdigest())
                             for e in entries])
    (ROOT / 'PUBLICATION_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n', 'utf-8')
    return entries

transport.collect = collect
original_api = transport.api

def api(endpoint, payload=None, **kwargs):
    if endpoint == 'git/commits' and payload is not None:
        payload = dict(payload, message='Recognize historical prediction-range intent and diagnose disagreement against labeled OOF residuals')
    return original_api(endpoint, payload, **kwargs)

transport.api = api
if __name__ == '__main__':
    result = transport.publish(False)
    (ROOT / 'PUBLICATION_RECEIPT.json').write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + '\n', 'utf-8')
    print(json.dumps(result, ensure_ascii=False))
