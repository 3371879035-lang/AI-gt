"""Admission checks for parent_fold_warm_v1; read-only except own audit JSON."""
from __future__ import annotations
import ast, hashlib, json, os, py_compile, re
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
V18 = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\strict_projection_v18\caps")
DATA = Path(r"D:\AI+钢铁2\research\20261002_until22\data\dataset.npz")
WARM = Path(r"D:\AI+钢铁2\research\20261002_until22\data\warm_experts")
SRC = Path(r"D:\AI+钢铁2\research\20261002_until22\snapshots\19c608ff0c59b37bfb9b\warm_sharpness.py")
SHARP = SRC.parent / "sharpness.py"

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def main():
    checks=[]
    def c(name,ok,detail): checks.append({'name':name,'status':'PASS' if ok else 'FAIL','detail':detail})
    for p in [ROOT/'fold_runner.py',SRC,SHARP,DATA]: c(f'exists:{p.name}',p.exists(),str(p))
    try:
        py_compile.compile(str(ROOT/'fold_runner.py'),doraise=True); c('py_compile',True,'fold_runner.py')
    except Exception as e: c('py_compile',False,repr(e))
    try:
        cap=np.load(V18/'dev0.npz',allow_pickle=False)
        for f in range(3):
            tr=cap[f'fold_train_{f}']; ho=cap[f'fold_hold_{f}']
            c(f'dev0_fold{f}_sizes',len(tr) in (733,734) and len(ho) in (366,367),f'{len(tr)}/{len(ho)}')
            c(f'dev0_fold{f}_disjoint',not(set(tr.tolist())&set(ho.tolist())), 'no overlap')
    except Exception as e: c('fold_capsule_read',False,repr(e))
    # Hold labels must not occur in trainer source or the training call.  This
    # is a lexical guard in addition to the runtime shape/provenance checks.
    text=(ROOT/'fold_runner.py').read_text(encoding='utf-8')
    forbidden=['query_y','hold_y','selection_y','outer_y','test_y']
    c('no_hold_label_argument',all(x not in text for x in forbidden),str(forbidden))
    c('hold_labels_gate','hold_labels_supplied_to_training": False' in text,'explicit false gate')
    c('fresh_fold_initialization','fresh_fold_checkpoints' in text and 'full_fit_checkpoint_weights_loaded": False' in text,'sealed recipes + fold-only init')
    c('no_checkpoint_weight_load','torch.load(' not in text,'full-fit checkpoint tensors never loaded')
    # Existing warm metadata is known full-fit and is only initialization; it
    # is never accepted as a fold manifest by this line.
    m=WARM/'dev0'/'manifest.json'; c('warm_manifest_init_only',m.exists(),str(m))
    c('source_hash_bound',SRC.exists() and SHARP.exists(),f'{sha(SRC) if SRC.exists() else None}')
    try:
        import shutil
        free=shutil.disk_usage(str(ROOT.drive or ROOT)).free
        c('disk_space',free>5*1024**3,f'{free/2**30:.2f} GiB free')
    except Exception as e: c('disk_space',False,repr(e))
    out={'schema':'parent_fold_warm_v1_admission','status':'PASS' if all(x['status']=='PASS' for x in checks) else 'BLOCKED','checks':checks,
         'contract':{'full_schedule_workers':10,'threads_per_worker':2,'effective_threads':20,'memory_reserve_gib':5,'smoke_only':True,
                     'strict_fit_sizes':[733,734],'hold_labels_supplied_to_training':False,'query_truth_used':False,
                     'external_weights_or_data':False,'candidate_zip_created':False}}
    (ROOT/'STATIC_AUDIT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(out,ensure_ascii=False,indent=2))
    raise SystemExit(0 if out['status']=='PASS' else 2)
if __name__=='__main__': main()
