from env17 import *
zz=[]
for n in [3,5]:
 for s in SEEDS:
  z=dict(np.load(ROOT17/f'results/repeat_{n}_{s}.npz'));z.update(dict(np.load(ROOT17/f'results/repeat_additive_{n}_{s}.npz')));a=dict(np.load(ROOT17/f'results/paths_{n}_{s}.npz'));z['pair']=a['delta12_pair'];z['r8']=a['r8'];t=dict(np.load(ROOT17/f'results/width_{n}_{s}.npz'));zz.append((n,s,z,t))
configs=json.loads((ROOT17/'results/width_configs.json').read_text())
rows=[]
for target in [0,1]:
 for k in range(16):
  for w in [-1,-.5,.25,.5,1,1.5,2]:
   for mode in ['replace','delta']:
    scores={3:[],5:[]};gains=[]
    for n,s,z,t in zz:
     d=np.column_stack([1.5*z['lattice31'][:,0]+.25*z['anova86'][:,0]+.25*z['pair'][:,0],.5*z['lattice31'][:,1]+.5*z['anova86'][:,1]-z['additive71'][:,1]-.25*z['r8'][:,1]])
     if mode=='replace':d[:,target]-=[1.5,.5][target]*z['lattice31'][:,target];d[:,target]+=w*t['c'+str(k)][:,target]
     else:d[:,target]+=w*(t['c'+str(k)][:,target]-z['lattice31'][:,target])
     score=pooled_score(z['baseline']*np.exp(d));scores[n].append(score);gains.append(score-pooled_score(z['baseline']))
    rows.append(dict(target=target,k=k,weight=w,mode=mode,config=configs[k],mean3=float(np.mean(scores[3])),mean5=float(np.mean(scores[5])),mingain=min(gains),gains=gains))
for target in [0,1]:
 print('TARGET',target)
 for r in sorted([r for r in rows if r['target']==target],key=lambda x:-x['mean3'])[:8]:print(r)
(ROOT17/'results/width_combination.json').write_text(json.dumps(rows,indent=2))
