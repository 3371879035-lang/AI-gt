"""Recompute the reported numbers directly from saved row-level OOF predictions."""
from pathlib import Path
import json
import numpy as np
ROOT=Path(__file__).resolve().parent

def main():
 a=np.load(ROOT/'results/round8_final_oof.npz');y=a['actual'];report=json.loads((ROOT/'results/round8_validation_metrics.json').read_text());max_diff=0.
 for n in [5,3]:
  for seed in [20261031,42,20261101]:
   rows=[]
   for version in ['round7','round8']:
    p=a[f'{n}fold_{seed}_{version}'];wmape=abs(y-p).sum(0)/y.sum(0);score=float(100-50*wmape.sum());expected=report['metrics'][f'{n}fold'][str(seed)][version]['score'];max_diff=max(max_diff,abs(score-expected));rows.append({'version':version,'score':score,'wmape_iron':float(wmape[0]),'wmape_time':float(wmape[1])})
   print(json.dumps({'folds':n,'seed':seed,'rows':len(y),'metrics':rows}))
 assert max_diff<1e-10
 print('Maximum score/report difference:',max_diff)
if __name__=='__main__':main()
