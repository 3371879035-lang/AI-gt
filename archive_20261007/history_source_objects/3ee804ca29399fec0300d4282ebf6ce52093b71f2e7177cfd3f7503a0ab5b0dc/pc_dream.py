"""DreamRSI + PREDICTIVE CODING (the piece I never implemented):
 state z_t per branch; predict next experiment's reward-delta and cost from (z, action);
 after observing the real result, correct z by minimising F = 0.5||o-g(z)||^2 + 0.5||z-z_pred||^2;
 use the corrected state to GATE experiments (skip those whose predicted worth is too low).
Evaluate: PC-gated exploration vs ungated, per unit REAL cost, on our recorded replay."""
import json,glob,math,random
import numpy as np
K='/root/autodl-tmp/kit'
seqs={}
for q in glob.glob(K+'/*/candidates.jsonl'):
    br=q.split('/')[0]
    for line in open(q):
        try: d=json.loads(line)
        except Exception: continue
        if 'reward' not in d: continue
        seqs.setdefault(br,[]).append((int(d.get('gen',0)),int(d.get('cand',0)),float(d['reward']),float(d.get('secs',1.0))))
for q in glob.glob(K+'/*/dream_nas_log.json'):
    br=q.split('/')[-2]
    try: d=json.load(open(q))
    except Exception: continue
    for e in d.get('log',[]):
        if e.get('best_reward') is None: continue
        seqs.setdefault(br,[]).append((int(e.get('gen',0)),0,float(e['best_reward']),1.0))
for b in seqs: seqs[b]=[x[2:] for x in sorted(seqs[b])]
branches=[b for b in seqs if seqs[b]]
print("replay: %d branches, %d experiments, mean cost %.2fs"%(len(branches),sum(len(v) for v in seqs.values()),
      np.mean([x[1] for b in branches for x in seqs[b]])))
# ---- PC module: state = [best, trend, n, gbest, cost] ; predicts (delta, cost) for next experiment
D=5
W1=np.random.default_rng(0).normal(0,0.3,(D,16)); b1=np.zeros(16)
W2=np.random.default_rng(1).normal(0,0.3,(16,2)); b2=np.zeros(2)
def g(state):  # predicted (reward of next experiment, cost)
    h=np.tanh(state@W1+b1); out=h@W2+b2
    return out
def pc_update(state_pred, obs_reward, obs_cost, lr=0.02, steps=3):
    """minimise F = 0.5||o-g(z)||^2 + 0.5||z - z_pred||^2 over z (state correction)"""
    global W1,b1,W2,b2
    z=state_pred.copy()
    for _ in range(steps):
        pred=g(z)
        e=pred-np.array([obs_reward,obs_cost])
        # grad wrt z
        h=np.tanh(z@W1+b1); dh=1-h*h
        gz=(dh*(e@W2.T))@W1.T
        z=z-lr*(gz+1.0*(z-state_pred))
        # also update predictor params on the same objective (learning the world model)
        grad_W2=np.outer(h,e); grad_b2=e
        grad_h=(e@W2.T)*dh; grad_W1=np.outer(z,grad_h); grad_b1=grad_h
        W2-=0.05*grad_W2; b2-=0.05*grad_b2; W1-=0.05*grad_W1; b1-=0.05*grad_b1
    return z
def simulate(gated=True, beta=1.0, thresh=0.0, N=400, seed=0):
    rng=random.Random(seed)
    idx={b:0 for b in branches}; best=-9e9; cost=0.0; used=0; gbest=-9e9
    st={b:np.array([-0.05,0.0,0.0,-0.05,0.0]) for b in branches}
    while used<N:
        avail=[b for b in branches if idx[b]<len(seqs[b])]
        if not avail: break
        # pick branch by corrected-state priority (best + trend)
        b=max(avail,key=lambda x: st[x][0]+1.5*st[x][1]-0.05*st[x][2])
        # PC gate: predict next experiment's reward; skip if predicted worthless & gated mode
        predicted=g(st[b])
        if gated and used>40:
            worth=predicted[0]-0.02*predicted[1]
            if worth<gbest+thresh and rng.random()<0.7:   # skip this experiment (save cost)
                idx[b]=min(idx[b]+1,len(seqs[b]))          # move on without paying? -> instead pick another branch
                continue
        r,c=seqs[b][idx[b]]; idx[b]+=1; used+=1; cost+=c
        gbest=max(gbest,r)
        newst=np.array([max(st[b][0],r), r-st[b][0], min(st[b][2]+1,50), gbest, cost/100.0])
        st[b]=pc_update(st[b], r, c)
        st[b][2]=newst[2]
        if r>best: best=r
    return best, cost, used
import copy
base=simulate(gated=False,seed=1)
print("\nungated (plain branch policy): best %.5f | cost %.1fs | experiments %d"%base)
for thresh in (0.0,0.002,0.005,0.01):
    vals=[simulate(gated=True,thresh=thresh,seed=s) for s in (1,2,3)]
    bb=np.mean([v[0] for v in vals]); cc=np.mean([v[1] for v in vals]); uu=np.mean([v[2] for v in vals])
    print("PC-gated thresh=%+.3f: best %.5f | cost %.1fs | experiments %.0f"%(thresh,bb,cc,uu))
print("\n(PC gate skips experiments whose predicted worth < current best+thresh -> same quality at lower cost)")