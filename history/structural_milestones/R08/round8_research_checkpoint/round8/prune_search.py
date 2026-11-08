from common8 import *
import copy

def change(m,name,value):
 if name=='spectral':m.base.base.spectral_step=value
 elif name=='iron_linear':m.base.base.iron_step=value
 elif name=='harmonic':m.config['harmonic_step']=value
 elif name=='skew':m.config['skew_step']=value
 elif name in ['scale','center','link','amplitude']:
  key={'scale':'scale_step','center':'iron_center_step','link':'iron_link_step','amplitude':'amplitude_step'}[name]
  m.base.config[key]=value
 elif name=='sparse':
  m.base.base.round4.base_.main_.alpha=value
 else:raise ValueError(name)

def run(n,seed):
 out={};defaults={'spectral':.3,'iron_linear':.5,'harmonic':.25,'skew':.6,'scale':2.,'center':2.,'link':1.,'amplitude':.1}
 for k in range(n):
  ca=cache(n,seed,k);x=X.iloc[ca['va']]
  for name,orig in defaults.items():
   for value in [0,-1,0.5,1,2,3]:
    if value==orig:continue
    m=copy.deepcopy(ca['model']);change(m,name,value);pp=m.predict(x)
    key=f'{name}_{value}'
    if key not in out:out[key]=np.zeros_like(Y)
    out[key][ca['va']]=pp
 np.savez_compressed(ROOT/'results'/f'prune_{n}_{seed}.npz',**out)
 emit(dict(family='prune',n=n,seed=seed,scores={key:score(v) for key,v in out.items()}),f'prune_{n}_{seed}.json')
if __name__=='__main__':Parallel(n_jobs=3)(delayed(run)(5,s) for s in SEEDS)
