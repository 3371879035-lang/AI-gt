"""GRPO over the 4-ACTION controller program (continue/deepen/branch/stop).
Controller params: kill_frac (stop), clone_frac (deepen vs branch), mut_strength (deepen radius).
Each candidate controller is run on replays of the real history; group-relative advantages update the sampler."""
import json,glob,math,random,os
import numpy as np
K='/root/autodl-tmp/kit'
seqs={}
for q in glob.glob(K+'/*/dream_nas_log.json'):
    br=q.split('/')[-2]
    try: d=json.load(open(q))
    except Exception: continue
    h=[(int(e.get('gen',0)),float(e['best_reward'])) for e in d.get('log',[]) if e.get('best_reward') is not None]
    if h: seqs[br]=sorted(h)
branches=sorted(seqs)
tot=sum(len(v) for v in seqs.values())
print("replay:",len(branches),"branches,",tot,"records")
# gene-space for mutation distance (used by 'deepen')
def cfg_of(br):
    return br
def simulate(kill_frac,clone_frac,mut_strength,N=300,seed=0,mut_radius=1):
    """simulate the 4-action controller on the replay: episodes of continue/deepen/branch/stop"""
    rng=random.Random(seed)
    idx={b:0 for b in branches}; active=list(branches); best=-9e9; used=0
    stats={b:[0.0,0] for b in branches}   # [sum reward, count]
    while used<N:
        avail=[b for b in active if idx[b]<len(seqs[b])]
        if not avail:
            # branch: revive/add directions
            cand=[b for b in branches if idx[b]<len(seqs[b])]
            if not cand: break
            active=list(dict.fromkeys(active+[rng.choice(cand)]))
            continue
        # stop: drop worst-kill_frac by recent performance
        active=[b for b in active if idx[b]<len(seqs[b])]
        if len(active)>3:
            rec={b:(seqs[b][idx[b]-1][1] if idx[b]>0 else -9) for b in active}
            k=max(1,int(len(active)*kill_frac)); worst=sorted(active,key=lambda b:rec[b])[:k]
            active=[b for b in active if b not in worst]
        # choose between deepen (top recent) and branch (random)
        if rng.random()<clone_frac and active:
            rec={b:(seqs[b][idx[b]-1][1] if idx[b]>0 else -9) for b in active}
            b=max(active,key=lambda x:rec[x])
        else:
            b=rng.choice(active) if active else rng.choice(branches)
        if idx[b]>=len(seqs[b]): continue
        _,r=seqs[b][idx[b]]; idx[b]+=1; used+=1
        if r>best: best=r
        # deepen: mutation strength adds 'bonus' exploration on the same branch
        if rng.random()<mut_strength and idx[b]<len(seqs[b]):
            _,r2=seqs[b][idx[b]]; idx[b]+=1; used+=1
            if r2>best: best=r2
    return best
# ---- GRPO over controller params ----
KS=[0.2,0.4,0.6]; CL=[0.3,0.5,0.7,0.9]; MU=[0.0,0.2,0.4]
param_list=[(k,c,m) for k in KS for c in CL for m in MU]
logits=np.zeros(len(param_list))
G=8; ITERS=40; lr=0.3
best_hist=-9e9
for it in range(ITERS):
    p=np.exp(logits-logits.max()); p/=p.sum()
    grp=np.random.choice(len(param_list),size=G,p=p)
    Rs=[]
    for gi in grp:
        k,c,m=param_list[gi]
        Rs.append(float(np.mean([simulate(k,c,m,N=300,seed=s) for s in (1,2,3)])))
    Rs=np.array(Rs); adv=(Rs-Rs.mean())/(Rs.std()+1e-9)
    grad=np.zeros_like(logits)
    for gi,a in zip(grp,adv): grad[gi]+=a
    logits=logits+lr*grad/G
    bi=int(np.argmax(logits)); best_hist=max(best_hist,Rs.max())
    if it%8==0 or it==ITERS-1:
        k,c,m=param_list[bi]
        print("it %2d bestR %.5f | learned top: kill=%.2f clone=%.2f mut=%.2f"%(it,Rs.max(),k,c,m),flush=True)
k,c,m=param_list[int(np.argmax(logits))]
print("\nLEARNED CONTROLLER: kill_frac=%.2f  clone_frac=%.2f  mut_strength=%.2f"%((k,c,m)))
print("baseline hand-set: kill=0.50 clone=0.60 mut=0.00")
for name,par in (("hand-set",(0.5,0.6,0.0)),("learned",(k,c,m)),("always-branch",(0.2,0.0,0.0))):
    vals=[simulate(par[0],par[1],par[2],N=300,seed=s) for s in range(8)]
    print("  %-14s V=%.5f ± %.5f"%(name,np.mean(vals),np.std(vals)))
json.dump({'kill_frac':k,'clone_frac':c,'mut_strength':m},open(K+'/ctl_policy.json','w'),indent=1)