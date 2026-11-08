"""Recompute scores from saved OOF records. This is evaluation, not new training."""
from env18 import *
import argparse
p=argparse.ArgumentParser();p.add_argument('--seeds',nargs='+',type=int,default=SEEDS+[170731,180731]);p.add_argument('--folds',nargs='+',type=int,default=[3,5]);a=p.parse_args()
results=[]
for n in a.folds:
 for s in a.seeds:
  pred=np.zeros_like(Y);base=np.zeros_like(Y);count=np.zeros(len(Y),dtype=int)
  for k,(tr,va) in enumerate(fold_indices(n,s,len(Y))):
   file=ROOT18/f'validation/{n}_{s}_{k}.npz'
   if not file.exists():raise FileNotFoundError(f'Missing fold record: {file}. Run validate first.')
   z=np.load(file)
   assert np.array_equal(z['train_indices'],tr) and np.array_equal(z['validation_indices'],va) and np.array_equal(z['actual'],Y[va])
   pred[va]=z['candidate'];base[va]=z['baseline'];count[va]+=1
  assert np.all(count==1)
  results.append(dict(folds=n,seed=s,round16=metrics(Y,base),candidate=metrics(Y,pred)))
means={n:float(np.mean([r['candidate']['score'] for r in results if r['folds']==n and r['seed'] in SEEDS])) for n in a.folds if any(s in SEEDS for s in a.seeds)}
print(json.dumps(dict(scope='Recomputation of saved OOF predictions; no new fitting.',partitions=results,original_development_seed_means=means),ensure_ascii=False,indent=2))
