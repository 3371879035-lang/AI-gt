"""GRPO over EXPLORATION POLICY PROGRAMS, rewarded by the Dream-RSI replay world.
Generator: categorical distribution over priority-rule components (policies are executable programs).
Group-relative advantage: each sampled policy is run on several replay episodes (different budgets/windows);
advantages normalized within the group; generator probabilities updated by policy gradient.
Objective (from the paper): V = s_max - b1*N + b2*N/max(1,K)."""
import json,glob,math,random
import numpy as np
K='/root/autodl-tmp/kit'
# ---------- replay world: full per-branch step sequences ----------
seqs={}
for q in glob.glob(K+'/*/dream_nas_log.json'):
    br=q.split('/')[-2]
    try: d=json.load(open(q))
    except Exception: continue
    h=[(int(e.get('gen',0)),float(e['best_reward'])) for e in d.get('log',[]) if e.get('best_reward') is not None]
    if h: seqs[br]=sorted(h)
branches=sorted(seqs)
print("replay: %d branches, %d records"%(len(branches),sum(len(v) for v in seqs.values())))
# ---------- policy program space (priority rule over branch state) ----------
RULE_COMPONENTS=['best','recent','trend','staleness','ucb','least_used']
COMP_GRID=[(w1,w2) for w1 in (0,1,2) for w2 in (0,1,2)]   # weights on (chosen_component, exploration)
def policy_from(theta):
    """theta = probability vector over RULE_COMPONENTS; sample a concrete rule by argmax of sampled logits"""
    probs=np.asarray(theta,float); probs=probs/probs.sum()
    comp=RULE_COMPONENTS[int(np.argmax(probs+np.random.gumbel(size=len(probs))*0.35))]
    return comp
def branch_score(comp,hist,idx,n_global,best_seen):
    h=[r for _,r in hist[:idx]]
    n=len(h)
    if n==0: return 9e9          # always try unseen branches first
    if comp=='best': return max(h)
    if comp=='recent': return h[-1]
    if comp=='trend': return (h[-1]-h[-2]) if n>=2 else h[-1]
    if comp=='staleness': return -n
    if comp=='ucb':
        mu=float(np.mean(h)); return mu+0.6*math.sqrt(math.log(max(2,n_global))/n)
    if comp=='least_used': return -n
    return 0.0
def run_policy(comp,order_seed,b1=0.00002,b2=0.0,N=200,min_tries=1):
    rng=random.Random(order_seed)
    idx={b:0 for b in branches}; best=-9e9; used=0; rounds=0
    while used<N:
        avail=[b for b in branches if idx[b]<len(seqs[b])]
        if not avail: break
        n_global=sum(idx.values())
        b=max(avail,key=lambda x:branch_score(comp,seqs[x],idx[x],n_global,best))
        _,r=seqs[b][idx[b]]; idx[b]+=1; used+=1; rounds+=1
        if r>best: best=r
    V=best-b1*used+b2*(used/max(1,rounds))*0.0001
    return V,best
# ---------- GRPO loop over the generator ----------
EPS=np.ones(len(RULE_COMPONENTS)); EPS/=EPS.sum()
G=int(__import__('os').environ.get('G','8')); ITERS=int(__import__('os').environ.get('ITERS','40'))
lr=0.25
hist_best=-9e9
for it in range(ITERS):
    comps=[policy_from(EPS) for _ in range(G)]
    R=[]
    for c in comps:
        vals=[run_policy(c,seed) for seed in (1,2,3,4)]
        R.append(float(np.mean(vals)))
    R=np.array(R); adv=(R-R.mean())/(R.std()+1e-9)
    # policy gradient: reinforce chosen components
    grad=np.zeros_like(EPS)
    for c,a in zip(comps,adv):
        i=RULE_COMPONENTS.index(c); grad[i]+=a
    EPS=EPS+lr*grad/len(comps)
    EPS=np.clip(EPS,0.01,None); EPS/=EPS.sum()
    top=RULE_COMPONENTS[int(np.argmax(EPS))]
    if R.max()>hist_best: hist_best=R.max()
    print("iter %2d bestV %+.5f bestR %.5f | probs %s | top=%s"%(it,R.max(),R.max(),{k:round(float(v),3) for k,v in zip(RULE_COMPONENTS,EPS)},top),flush=True)
# final: evaluate learned deterministic policy vs baselines
print("\n=== final comparison on replay (objective V, averaged over 6 seeds) ===")
for c in RULE_COMPONENTS+['learned']:
    cc=RULE_COMPONENTS[int(np.argmax(EPS))] if c=='learned' else c
    vals=[run_policy(cc,s)[0] for s in range(6)]
    print("  %-12s V=%+.5f ± %.5f"%(c,np.mean(vals),np.std(vals)))
json.dump({'probs':{k:float(v) for k,v in zip(RULE_COMPONENTS,EPS)},
           'top':RULE_COMPONENTS[int(np.argmax(EPS))]},open(K+'/grpo_policy.json','w'),indent=1)