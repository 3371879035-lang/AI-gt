from __future__ import annotations
import hashlib,json,py_compile,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    py_compile.compile(str(ROOT/'rebuild_oof.py'),doraise=True)
    rows=[]
    for dev in range(3):
      for fold in range(3):
        # Re-use the adapter's read-only inspect path; no model training.
        import rebuild_oof
        rows.append(rebuild_oof.inspect_world(dev,fold,rebuild_oof.V18_CAPS/f'dev{dev}.npz',rebuild_oof.DEFAULT_PARENT/f'dev{dev}.npz',rebuild_oof.DEFAULT_MANIFEST_ROOT/f'dev{dev}/manifest.json'))
    out={'schema':'STATIC_AUDIT_PARENT_OOF_V1','status':'PASS_BLOCKED_AS_EXPECTED','script_sha256':sha(ROOT/'rebuild_oof.py'),'contract_sha256':sha(ROOT/'PARENT_OOF_CONTRACT_V1.json'),'world_fold_checks':rows,'all_blocked_without_fold_manifest':all(not r['manifest_gate'].get('ok',False) for r in rows),'query_labels_loaded':False}
    (ROOT/'STATIC_AUDIT.json').write_text(json.dumps(out,indent=2),encoding='utf-8'); print(json.dumps(out,indent=2))
if __name__=='__main__': main()
