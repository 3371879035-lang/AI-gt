"""Descriptive row bootstrap only; does not correct repeated development selection."""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent;WORK=HERE.parent
sys.path.insert(0,str(WORK/'v20y_final_20260926'));import core


def interval(groups):
    rng=np.random.default_rng(9471);values=[]
    for _ in range(2000):
        numerator=denominator=0.
        for y,delta in groups:
            ix=rng.integers(0,len(y),len(y))
            numerator+=delta[ix].sum();denominator+=y[ix].sum()
        values.append(float(50*numerator/denominator))
    return dict(replicates=2000,seed=9471,percentile_95=np.quantile(values,[.025,.975]).tolist(),
                positive_fraction=float(np.mean(np.array(values)>0)))


def main():
    data=core.read_train(WORK/'v20y_final_20260926/data');groups=[]
    for fold in ('dev0','dev1'):
        run=WORK/'structural_dream_20260927_r19b_oof_mix/runs'/fold/'jobs/iron_oof_mix'
        a=np.load(run/'prediction.npz');y=data.iloc[a['valid']].tap_iron.to_numpy(float)
        delta=np.abs(y-a['baseline_predictions'][:,0])-np.abs(y-a['raw'][:,0]);groups.append((y,delta))
    report=dict(development_pooled=interval(groups),
        limitation='Within-fold IID row bootstrap of fixed fitted models on reused development rows. No correction for adaptive model choice, correlations, or training-seed uncertainty; not independent confirmation or official-score probability.')
    for size in ('small','full'):
        p=HERE/'runs/r19b_size/jobs'/f'r19b_size_{size}'/'prediction.npz'
        if p.exists():
            a=np.load(p);y=data.iloc[a['valid']].tap_iron.to_numpy(float)
            delta=abs(y-a['baseline'][:,0])-abs(y-a['prediction'][:,0]);report[size]=interval([(y,delta)])
    (HERE/'PAIRED_UNCERTAINTY.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
