from common8 import *
from itertools import product

def main():
 base=np.stack([OLD[f'5fold_{s}_round7'] for s in SEEDS]);yy=np.broadcast_to(Y,base.shape)
 labels=['warp_time_sum4_1_3_3_0','warp_iron_all2_20_30_0_0','warp_iron_self2_1_30_0_0','warp_time_self2_20_3_3_0','shared_iron_harrell_0_0_base_0']
 # Resolve recorded labels exactly rather than rebuilding unknown paths.
 for p in sorted((ROOT/'results').glob('*5_20261031.json')):
  if 'shared_iron' in p.name:print(p.name,flush=True)
 labels=labels[:4]
 ds=[np.stack([np.load(ROOT/'results'/f'{l}_5_{s}.npz')['delta'] for s in SEEDS]) for l in labels]
 def scores(p):return 100-50*(abs(p-yy).sum(1)/Y.sum(0)).sum(1)
 grid=[-5,-3,-2,-1.5,-1,-.7,-.3,0,.3,.7,1,1.5,2,3,5]
 out=[]
 for a,b in product(grid,repeat=2):
  sc=scores(base*np.exp(a*ds[0]+b*ds[1]));out.append(dict(a=a,b=b,mean=float(sc.mean()),scores=sc.tolist()))
 out.sort(key=lambda a:-a['mean']);emit({'phase':'two_direction_grid','count':len(out),'top':out[:15]},'combination_grid.json')
 a,b=out[0]['a'],out[0]['b'];anchor=base*np.exp(a*ds[0]+b*ds[1]);ext=[]
 for j in [2,3]:
  for w in grid:
   sc=scores(anchor*np.exp(w*ds[j]));ext.append(dict(index=j,weight=w,mean=float(sc.mean()),scores=sc.tolist()))
 ext.sort(key=lambda a:-a['mean']);emit({'phase':'next_branch','count':len(ext),'top':ext[:15]},'combination_extension.json')
 sc=scores(base);emit({'baseline':sc.tolist(),'mean':float(sc.mean())})
 for field in np.load(ROOT/'results'/f'prune_5_{SEEDS[0]}.npz').files:
  pp=np.stack([np.load(ROOT/'results'/f'prune_5_{s}.npz')[field] for s in SEEDS]);v=scores(pp)
  if v.mean()>sc.mean():emit(dict(prune=field,mean=float(v.mean()),scores=v.tolist()))
if __name__=='__main__':main()
