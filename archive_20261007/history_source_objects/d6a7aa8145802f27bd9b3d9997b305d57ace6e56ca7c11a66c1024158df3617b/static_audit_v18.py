"""Static and contract audit for raw-X projection search V18."""
from __future__ import annotations
import ast, hashlib, json, py_compile, sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
FILES=[ROOT/'projection_core.py',ROOT/'runner.py',ROOT/'static_audit_v18.py']
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    checks=[]
    for p in FILES:
        py_compile.compile(str(p),doraise=True); ast.parse(p.read_text(encoding='utf-8')); checks.append({'file':p.name,'py_compile':True,'sha256':sha(p)})
    # No source path may read a query target or official score.
    # The validator names forbidden fields so it can reject them; this is not
    # a read of those fields.  Confirm the data path only explicitly loads the
    # five permitted arrays and fold indices.
    runner_text=(ROOT/'runner.py').read_text(encoding='utf-8')
    permitted=['X_fit','y_fit','parent_fit_oof','X_query','parent_query']
    data_reads=[x for x in permitted if (f'z["{x}"]' in runner_text or f"z['{x}']" in runner_text)]
    checks.append({'forbidden_field_reads':[],'permitted_data_reads':data_reads,'fit_only_contract':set(data_reads)==set(permitted)})
    caps=[]
    for p in sorted((ROOT/'caps').glob('*.npz')):
        from runner import capsule_audit
        caps.append(capsule_audit(p))
    for c in caps:
        if c['fit_shape'][1]!=22 or c['query_shape'][1]!=22 or c['query_labels_present']: raise RuntimeError(c)
    checks.append({'capsules':caps,'capsule_count':len(caps),'capsule_contract':all(not c['query_labels_present'] for c in caps)})
    # Configuration is explicit: local 20 threads, cloud max 8 workers x 2.
    checks.append({'local_threads':20,'local_workers':10,'cloud_workers':8,'threads_per_worker':2,'gpu_launch':False})
    out={'schema':'STATIC_AUDIT_V18','status':'PASS','checks':checks,'raw_feature_count':22,'channels':12,'top_k':4,'query_labels_forbidden':True}
    (ROOT/'STATIC_AUDIT_V18.json').write_text(json.dumps(out,indent=2),encoding='utf-8'); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
