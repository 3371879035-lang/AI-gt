import numpy as np,pandas as pd
from pathlib import Path
root=Path(r"D:\AI+钢铁")
out=root/'research/cross_project_diagnosis_20261004/new_method_v1/operator_learning/parent_anchored_operator_v1/parent_oof_run'
f=pd.read_csv(root/'复赛_train/train_features.csv'); s=pd.read_csv(root/'复赛_train/train_samples.csv'); d=s.merge(f,on='sample_id',sort=False,validate='one_to_one')
cols=[c for c in f.columns if c!='sample_id']
raw=np.c_[d[cols].to_numpy(float), d['spout_no'].to_numpy(float)-1]
for fi in range(3):
 p=out/f'fold{fi}/parent_predictions.npz'; z=np.load(p); np.savez_compressed(p, train_pred=z['train_pred'],held_pred=z['held_pred'],train_y=z['train_y'],held_y=z['held_y'],train_indices=z['train_indices'],held_indices=z['held_indices'],train_raw22=raw[z['train_indices']],held_raw22=raw[z['held_indices']])
 print(fi,p.stat().st_size)
