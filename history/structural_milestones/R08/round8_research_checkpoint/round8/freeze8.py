from common8 import *
from itertools import product
from scipy.optimize import minimize
base=np.stack([OLD[f'5fold_{s}_round7'] for s in SEEDS]);yy=Y[None]
configs=[dict(target='time',warp='sum4',strength=1,center_reg=3,scale_prior=3,weight=0),dict(target='iron',warp='all2',strength=20,center_reg=30,scale_prior=0,weight=0),dict(target='iron',warp='self2',strength=1,center_reg=30,scale_prior=0,weight=0)]
labels=['warp_'+ '_'.join(str(c[k]) for k in ['target','warp','strength','center_reg','scale_prior','weight']) for c in configs]
ds=np.stack([np.stack([np.load(ROOT/'results'/f'{l}_5_{s}.npz')['delta'] for s in SEEDS]) for l in labels],axis=0)
records=[]
def evaluate(w):
 p=base*np.exp(np.einsum('i,iskj->skj',w,ds));ss=100-50*(abs(p-yy).sum(1)/Y.sum(0)).sum(1);return ss

def obj(w):
 ss=evaluate(w);records.append({'weights':list(map(float,w)),'scores':ss.tolist(),'mean':float(ss.mean())});return -ss.mean()
for start in [[-1.5,.7,-.7],[0,0,0],[-3,1,-2]]:
 minimize(obj,start,method='Powell',bounds=[(-5,5)]*3,options={'xtol':.01,'ftol':1e-9,'maxiter':15})
best=max(records,key=lambda a:a['mean']);w=np.round(best['weights'],1);sc=evaluate(w)
cfg={'version':'round8_research_20261031','corrections':[dict(model=c,step=float(a)) for c,a in zip(configs,w)],'selection':'Greedy extension and signed extrapolation, followed by bounded coordinate/Powell refinement on three reused five-fold development partitions. Rounded to one decimal before three-fold check. No three-fold outcome used in this selector.','fivefold_screening_scores':sc.tolist(),'fivefold_screening_mean':float(sc.mean())}
(ROOT/'round8_config.json').write_text(json.dumps(cfg,ensure_ascii=False,indent=2))
emit({'evaluations':len(records),'best_unrounded':best,'frozen':cfg},'final_combination_selection.json')
np.savez_compressed(ROOT/'results/combination_search.npz',weights=np.array([r['weights'] for r in records]),scores=np.array([r['scores'] for r in records]))
