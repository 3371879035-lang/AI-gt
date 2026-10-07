import numpy as np
from pathlib import Path
root=Path(r"D:\AI+钢铁\research\cross_project_diagnosis_20261004\new_method_v1\operator_learning\parent_anchored_operator_v1\parent_oof_run")
for fi in range(3):
 z=np.load(root/f'fold{fi}/parent_predictions.npz')
 fo=root/f'fold{fi}'
 np.savez_compressed(fo/'train_packet.npz',raw22=z['train_raw22'],y=z['train_y'],parent_pred=z['train_pred'])
 np.savez_compressed(fo/'held_features.npz',raw22=z['held_raw22'],parent_pred=z['held_pred'])
 np.savez_compressed(fo/'held_labels.npz',y=z['held_y'])
