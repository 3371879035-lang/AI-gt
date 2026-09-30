"""Path B: retrain ONE expert of 求放过_T2_6seed_ProductTime_322 (diagnostic only).
Usage: python train_one_seed.py <seed> <out.npz>
CAUTION: fresh training is machine dependent (measured mean |dt| ~0.23 s on a GitHub runner),
so the AUTHORITATIVE reproduction path is predict.py (frozen predictions, no training)."""
import sys, json, hashlib
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
import importlib.util
spec=importlib.util.spec_from_file_location('dist', H/'distribution.py')
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
sys.path.insert(0,str(H.parents[1]/'code'))
sys.path.insert(0,str(Path(r'D:\AI+钢铁\repro_repo')/'work'/'v20y_final_20260926'))
import core
seed=int(sys.argv[1]); out=Path(sys.argv[2])
recipe=json.loads((H/'recipe.json').read_text(encoding='utf-8'))
data=core.read_train(Path(r'D:\AI+钢铁\repro_repo')/'work'/'v20y_final_20260926'/'data')
x=data[core.ALL_FEATURES].to_numpy(float); y=data[['tap_iron','tap_time_len']].to_numpy(float)
test=core.read_test(Path(r'D:\AI+钢铁\repro_repo')/'work'/'v20y_final_20260926'/'data')
xe=test[core.ALL_FEATURES].to_numpy(float)
pred,meta=m.fit_predict(recipe,x,y,xe,seed=seed,feature_names=core.ALL_FEATURES)
np.savez_compressed(out,pred=pred,selected_epochs=np.array(meta['selected_epochs']))
print('seed',seed,'epochs',meta['selected_epochs'],'sha',hashlib.sha256(out.read_bytes()).hexdigest()[:16])
