"""Extract w07 parent time column for the 322 test rows (same model family as iron_w07_oof)."""
import sys, os, json, importlib.util
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import numpy as np
KIT=Path(r"D:\AI+钢铁2\research\20261002_until22\user_requested_E235\MODEL_REPRODUCTION")
def module(name,p):
    s=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(s); sys.modules[name]=m; s.loader.exec_module(m); return m
sys.path.insert(0,str(KIT))
# manifest hash check
import hashlib
man=json.loads((KIT/"E235_ARTIFACT_MANIFEST.json").read_text("utf-8"))
bad=[n for n,d in man.items() if hashlib.sha256((KIT/n).read_bytes()).hexdigest()!=d]
print("manifest mismatches:",bad)
runtime=module("rt",KIT/"t2/runtime.py")
helper=module("exp",KIT/"export_requested_e235.py")
frame=runtime.read_frame(KIT/"data","test")
print("test frame",frame.shape)
parent=helper.w07(frame,KIT,runtime)
np.save(r"Z:\research\iron_w07_test_parent.npy",parent)
ref=np.array([float(x) for x in Path(r"Z:\REPRO_KIT_POOL141\inputs\e235_iron.txt").read_text(encoding="utf-8").split()])
print("iron == e235_iron.txt:", np.array_equal(parent[:,0],ref), " max|d|=%.3e"%np.max(np.abs(parent[:,0]-ref)))
print("time mean %.6f"%parent[:,1].mean())
print("saved Z:\\research\\iron_w07_test_parent.npy")