"""Publish only historical score provenance and aggregate disagreement evidence."""
from pathlib import Path
import importlib.util
import hashlib
import json

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('owned_history_publication', ROOT.parent/'20261002_until22/publication.py')
publication = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publication)
transport = publication.transport
prefix = transport.PREFIX + 'complete_history_20261003/'
NAMES = ('analyze_complete_history.py', 'audit_remote.py', 'publish_history.py',
         'COMPLETE_SUBMITTED_HISTORY.json', 'HISTORY_REVIEW.md', 'REMOTE_BRANCHES.json')

def no_raw_rows(value):
    if isinstance(value, dict):
        for k,v in value.items():
            if k in ('sample_id', 'pred_tap_iron', 'pred_tap_time_len', 'truth', 'valid_pred', 'train_pred'):
                raise ValueError('A row-level field is outside publication scope: ' + k)
            no_raw_rows(v)
    elif isinstance(value, list):
        if len(value) == 322:
            raise ValueError('Unexpected row-count array outside publication scope')
        for v in value:
            no_raw_rows(v)

def collect():
    entries=[]
    for name in NAMES:
        raw=(ROOT/name).read_bytes()
        if len(raw)>500_000:raise ValueError('Unexpectedly large source/aggregate file')
        content=raw.decode('utf-8-sig')
        if name.endswith('.json'):no_raw_rows(json.loads(content))
        entries.append(dict(path=prefix+name,mode='100644',type='blob',content=content))
    manifest=dict(branch=transport.BRANCH,
        no_checkout_index_head_or_other_ai_files_modified=True,
        raw_prediction_rows_labels_data_weights_published=False,
        files=[dict(path=e['path'],sha256=hashlib.sha256(e['content'].encode()).hexdigest()) for e in entries])
    (ROOT/'PUBLICATION_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n','utf-8')
    return entries

transport.collect=collect
original_api=transport.api
def api(endpoint,payload=None,**kwargs):
    if endpoint=='git/commits' and payload is not None:
        payload=dict(payload,message='Recover 44 historical scored versions, verify 41 artifacts, and correct the seven-package-only disagreement audit')
    return original_api(endpoint,payload,**kwargs)
transport.api=api

if __name__=='__main__':
    result=transport.publish(False)
    (ROOT/'PUBLICATION_RECEIPT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(result,ensure_ascii=False))
