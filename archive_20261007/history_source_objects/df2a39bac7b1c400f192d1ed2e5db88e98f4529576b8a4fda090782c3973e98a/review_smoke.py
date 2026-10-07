"""Read-only local review; labels are loaded here after training, never passed to trainer."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import argparse

BASE = Path(__file__).resolve().parent
V18 = Path(r"D:\AI+钢铁4\research\overnight_cpu_20261005\strict_projection_v18\caps")

def wmape(pred, truth):
    return float(np.abs(np.asarray(pred)-np.asarray(truth)).sum()/np.abs(np.asarray(truth)).sum())

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run',type=Path,default=BASE/'runs'/'dev0_fold0'); args=ap.parse_args(); run=args.run
    cap=np.load(V18/'dev0.npz',allow_pickle=False)
    ho=cap['fold_hold_0']
    truth=cap['y_fit'][ho]
    pred=np.load(run/'hold_prediction.npy')
    parent=cap['parent_fit_oof'][ho]
    result={
      'schema':'parent_fold_warm_v1_smoke_review', 'dev':0, 'fold':0,
      'hold_count':int(len(ho)), 'hold_idx_source':'strict_projection_v18',
      'trainer_hold_labels_supplied':False,
      'fold_hold_time_wmape':wmape(pred[:,1],truth[:,1]),
      'parent_hold_time_wmape':wmape(parent[:,1],truth[:,1]),
      'fold_hold_iron_wmape':wmape(pred[:,0],truth[:,0]),
      'parent_hold_iron_wmape':wmape(parent[:,0],truth[:,0]),
      'delta_time_wmape':wmape(pred[:,1],truth[:,1])-wmape(parent[:,1],truth[:,1]),
      'delta_iron_wmape':wmape(pred[:,0],truth[:,0])-wmape(parent[:,0],truth[:,0]),
      'interpretation':'Smoke timing/provenance check only; one fold and one selected epoch are not a candidate or full OOF evidence.'
    }
    (run/'REVIEW.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=='__main__': main()
