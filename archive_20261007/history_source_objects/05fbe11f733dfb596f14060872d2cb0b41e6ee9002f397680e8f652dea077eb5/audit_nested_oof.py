from __future__ import annotations
import hashlib,json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent
RUN=ROOT/'runs'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    checks=[]
    for d in range(3):
        p=RUN/f'dev{d}_nested_parent_oof.npz'; s=RUN/f'dev{d}_STATUS.json'
        z=np.load(p,allow_pickle=False); j=json.loads(s.read_text(encoding='utf8'))
        tr=z['fold_train_global']; ho=z['fold_hold_global']; po=z['parent_fit_oof']; pq=z['parent_query']
        ok=(len(np.unique(tr))==len(tr) and len(np.unique(ho))==len(ho) and not np.intersect1d(tr,ho).size
            and po.shape==(len(tr),2) and pq.shape==(len(ho),2) and np.isfinite(po).all() and np.isfinite(pq).all()
            and (po>0).all() and (pq>0).all()
            and j['outer_hold_labels_passed_to_fit'] is False
            and j['outer_hold_labels_used_for_selection'] is False
            and all(x['validation_labels_passed_to_fit'] is False for x in j['inner_fits']))
        checks.append({'dev':d,'status':'PASS' if ok else 'FAIL','packet_sha256':sha(p),'status_file_sha256':sha(s),
                       'fit_rows':len(tr),'hold_rows':len(ho),'overlap':int(np.intersect1d(tr,ho).size)})
    report={'schema':'legal_nested_parent_oof_v25_audit','status':'PASS' if all(c['status']=='PASS' for c in checks) else 'FAIL',
            'checks':checks,'builder_source_sha256':sha(ROOT/'build_nested_oof.py')}
    (ROOT/'AUDIT.json').write_text(json.dumps(report,indent=2,sort_keys=True),encoding='utf8'); print(json.dumps(report,indent=2))
if __name__=='__main__': main()
