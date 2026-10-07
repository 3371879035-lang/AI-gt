"""Dream-RSI replay: use the recorded exploration history to TEST EXPLORATION POLICIES offline.
History = every recorded attempt (worker/branch, generation, best config, reward, timestamp).
Policies decide: which branch to continue / when to stop / how to allocate budget.
Objective V = best_score_found - beta1*attempts + beta2*attempts/max(1,rounds)   (quality vs cost)."""
import json,glob,os,re,math
import numpy as np
from pathlib import Path
K='/root/autodl-tmp/kit'
# ---------- 1) build replay history ----------
recs=[]   # (branch, step, reward)
for q in glob.glob(K+'/*/dream_nas_log.json'):
    br=q.split('/')[-2]
    try: d=json.load(open(q))
    except Exception: continue
    for e in d.get('log',[]):
        r=e.get('best_reward')
        if r is None: continue
        recs.append({'branch':br,'step':int(e.get('gen',0)),'reward':float(r),
                     'cfg':json.dumps(e['best']['cfg'],sort_keys=True)[:200]})
# tree-RSI worlds
for q in glob.glob(K+'/rsi_tree_*.json'):
    try: d=json.load(open(q))
    except Exception: continue
    br='rsit_'+Path(q).stem[-3:]
    for i,w in enumerate(d.get('best',[])):
        recs.append({'branch':br,'step':i,'reward':float(w['score']),'cfg':json.dumps(w['tree'])[:200]})
print("replay history: %d records, %d branches"%(len(recs),len(set(r['branch'] for r in recs))))
by={}
for r in recs: by.setdefault(r['branch'],[]).append(r)
for b in by: by[b].sort(key=lambda x:x['step'])
# ---------- 2) policies ----------
def simulate(policy,beta1=0.00002,beta2=0.0,max_steps=200,target=None):
    """reveal results step by step; policy chooses a branch each step; returns objective"""
    idx={b:0 for b in by}; best=-9e9; used=0; seq=[]; rounds=0
    while used<max_steps:
        avail=[b for b in by if idx[b]<len(by[b])]
        if not avail: break
        b=policy(avail,by,idx,best,seq)
        if b is None: break
        r=by[b][idx[b]]; idx[b]+=1; used+=1; seq.append((b,r['reward']))
        best=max(best,r['reward']); rounds+=1
        if target is not None and best>=target: break
    V=best-beta1*used+beta2*(used/max(1,rounds))*0.0001
    return {'best':best,'used':used,'V':V,'seq':seq}
def pol_roundrobin(avail,by,idx,best,seq): return avail[0]
def pol_bestabs(avail,by,idx,best,seq):    # continue the branch whose best so far is highest
    def sc(b):
        h=[x['reward'] for x in by[b][:idx[b]]]
        return max(h) if h else -9e9
    return max(avail,key=sc)
def pol_trend(avail,by,idx,best,seq):      # continue the branch with best recent improvement
    def sc(b):
        h=[x['reward'] for x in by[b][:idx[b]]]
        if len(h)==0: return -9e9
        if len(h)<2: return h[-1]
        return h[-1]-h[-2]
    return max(avail,key=sc)
def pol_ucb(avail,by,idx,best,seq,c=0.02):
    n=len(seq); 
    def sc(b):
        h=[x['reward'] for x in by[b][:idx[b]]]
        if not h: return 9e9
        mu=np.mean(h); nb=idx[b]
        return mu+c*math.sqrt(math.log(max(2,n))/nb)
    return max(avail,key=sc)
def pol_twostage(avail,by,idx,best,seq,k=3):
    # explore every branch k times, then commit to the top-trend branch
    if any(idx[b]<k for b in avail): return min(avail,key=lambda b:idx[b])
    return pol_trend(avail,by,idx,best,seq)
def pol_parallel_wide(avail,by,idx,best,seq):  # never abandon branches: least-used first (parallelism)
    return min(avail,key=lambda b:idx[b])
POLS={'round_robin':pol_roundrobin,'best_absolute':pol_bestabs,'trend_recent':pol_trend,
      'ucb':pol_ucb,'two_stage_then_trend':pol_twostage,'wide_parallel':pol_parallel_wide}
print("\n%-24s %8s %8s %10s"%("policy","best","used","V(b1=2e-5)"))
out={}
for nm,p in POLS.items():
    r=simulate(p)
    out[nm]=r
    print("%-24s %+8.5f %8d %10.6f"%(nm,r['best'],r['used'],r['V']))
# how fast does each policy reach the best-known score? (cost-to-quality)
best_known=max(r['reward'] for r in recs)
print("\nbest reward anywhere in history: %+.5f"%best_known)
for nm,p in POLS.items():
    for tgt in (best_known*0.999,0.002,0.001):
        r=simulate(p,target=tgt,max_steps=5000)
        if r['best']>=tgt:
            print("  %-24s reaches %+.4f using %d attempts"%(nm,tgt,r['used'])); break
json.dump({k:{'best':v['best'],'used':v['used'],'V':v['V']} for k,v in out.items()},open(K+'/replay_policy.json','w'),indent=1)