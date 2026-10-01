"""A locally learned exploration policy, with observed-tree replay.

This is a bounded structural DSL, not an autonomous source-writing LLM or a
reproduction of the complete Dream-RSI/RRSI papers. Predictions for unobserved
branches are explicitly estimates; replay returns recorded outcomes only.
"""
import copy,hashlib,json
import numpy as np
from architecture import DOMAINS,DEFAULT,critic

def identity(g):return hashlib.sha256(json.dumps(g,sort_keys=True).encode()).hexdigest()[:16]
def vector(g):
    return np.array([float(g[k]==v) for k,vs in DOMAINS.items() for v in vs]+[
      float(g['trunk']=='attention' and g['pc']),float(g['context']=='library' and g['trunk']=='product'),
      float(g['context']!='none' and g['anchor']=='spline'),float(g['interaction']=='triple' and g['pc'])])
def components(g):return {k for k,v in g.items() if v!=DEFAULT[k]}

class Surrogate:
    """Bayesian linear regression trained solely on this fold's search feedback."""
    def __init__(self,history):
        rows=[h for h in history if h.get('status')=='completed']
        self.n=len(rows);self.dim=len(vector(DEFAULT));self.mean=95.;self.weights=np.zeros(self.dim)
        self.cov=np.eye(self.dim);self.sigma=.1
        if rows:
            a=np.array([vector(h['graph']) for h in rows]);y=np.array([100-100*h['search_wmape'] for h in rows])
            self.mean=float(y.mean());self.cov=np.linalg.inv(a.T@a+np.eye(self.dim)*1.5)
            self.weights=self.cov@a.T@(y-self.mean)
            self.sigma=max(.05,float(np.sqrt(np.mean((y-self.mean-a@self.weights)**2))))
    def estimate(self,g):
        v=vector(g)
        return float(self.mean+v@self.weights),float(self.sigma*np.sqrt(1+v@self.cov@v))
    def record(self):return {'kind':'fold-local Bayesian linear learned structural surrogate','n':self.n,'mean':self.mean,
        'weights':self.weights.tolist(),'covariance':self.cov.tolist(),'residual_sigma':self.sigma,
        'future_branch_values':'estimates, never real replay outcomes'}

POLICY=dict(explore=.8,novelty=.12,cost=.015,gap=.3)
def priority(model,g,history,policy,parent=None):
    mu,unc=model.estimate(g);seen={k:sum(h['graph'][k]==g[k] for h in history) for k in DOMAINS}
    novelty=sum(1/np.sqrt(1+v) for v in seen.values())/len(seen)
    cost=(1.7 if g['trunk']=='attention' else 1.)+(1. if g['context']!='none' else 0.)+(.3 if g['pc'] else 0.)
    gap=max(0,parent.get('gap',0)) if parent else 0
    score=mu+policy['explore']*unc+policy['novelty']*novelty-policy['cost']*cost-policy['gap']*gap*100
    return float(score),{'predicted_time_score':mu,'uncertainty':unc,'novelty':float(novelty),'relative_cost_proxy':cost,'parent_gap':gap}

def replay(nodes,policy,budget=None):
    """Sequential, parent-reachable replay. Node outcome is hidden until picked."""
    if len({n['id'] for n in nodes})!=len(nodes):raise ValueError('Duplicate replay nodes')
    lookup={n['id']:n for n in nodes}
    if any(n['parent'] is not None and n['parent'] not in lookup for n in nodes):raise ValueError('Unobserved replay edge')
    if any('search_wmape' not in n for n in nodes):raise ValueError('No actual outcome: cannot replay')
    visible=[];selected=set();best=1.;trace=[];cost=0.;area=0.
    for _ in range(min(budget or len(nodes),len(nodes))):
        ready=[n for n in nodes if n['id'] not in selected and (n['parent'] is None or n['parent'] in selected)]
        if not ready:break
        model=Surrogate(visible)
        # Only graph metadata, not this node's reward, is passed to priority.
        nxt=max(ready,key=lambda n:(priority(model,n['graph'],visible,policy,lookup.get(n['parent']))[0],n['id']))
        selected.add(nxt['id']);visible.append(nxt);best=min(best,nxt['search_wmape']);cost+=nxt['seconds']
        area+=100-100*best;trace.append({'revealed':nxt['id'],'actual_search_wmape':nxt['search_wmape'],'best':best})
    return {'objective':area/max(len(trace),1)-.002*cost,'trace':trace,'seconds':cost,
      'all_values_observed':True,'unknown_branches_simulated':False}

def dream(history,previous,seed):
    rng=np.random.default_rng(seed);policies=[copy.deepcopy(previous)]
    for _ in range(63):
        p={k:float(np.clip(previous[k]*np.exp(rng.normal(0,.6)),.002,3)) for k in previous};policies.append(p)
    trials=[]
    # Prefix views of one fold's realized tree, not independent historical worlds.
    views=[history[:n] for n in sorted(set([min(4,len(history)),len(history)])) if n>0]
    for p in policies:
        replayed=[replay(v,p,max(2,(len(v)+1)//2)) for v in views]
        trials.append({'policy':p,'objective':float(np.mean([v['objective'] for v in replayed])),'views':replayed})
    winner=max(range(len(trials)),key=lambda i:trials[i]['objective'])
    return trials[winner]['policy'],{'candidates':len(trials),'winner':winner,'previous_objective':trials[0]['objective'],
      'winner_objective':trials[winner]['objective'],'trials':trials,'scope':'correlated prefix views of observed fold tree, retrospective optimization only'}

def proposals(history,policy,round_id,seed,count=4):
    rng=np.random.default_rng(seed);model=Surrogate(history);seen={identity(h['graph']) for h in history}
    best=min(h['search_wmape'] for h in history);recent=[h['search_wmape'] for h in history if h['round']==round_id-1]
    earlier=[h['search_wmape'] for h in history if h['round']<round_id-1]
    stalled=bool(earlier and min(recent)>=min(earlier)-1e-4)
    edit_budget=max(1,3-round_id);pool={}
    forbidden={(h['parent'],tuple(h['edit_signature'])) for h in history if h.get('rejected_edit',False)}
    for _ in range(500):
        independent=bool(rng.random()<.25);parent=None if independent else history[int(rng.integers(len(history)))]
        graph=dict(DEFAULT if independent else parent['graph'])
        keys=list(rng.choice(list(DOMAINS),size=int(rng.integers(1,edit_budget+1)),replace=False))
        if stalled:
            untouched=[k for k in DOMAINS if all(h['graph'][k]==DEFAULT[k] for h in history)]
            if untouched:keys[0]=untouched[int(rng.integers(len(untouched)))];keys=list(dict.fromkeys(keys))
        edits=[]
        for k in keys:
            old=graph[k];graph[k]=rng.choice([v for v in DOMAINS[k] if v!=old]).item()
            edits.append(f'{k}:{old}->{graph[k]}')
        try:critic(graph)
        except ValueError:continue
        hid=identity(graph)
        signature=tuple(sorted(edits))
        if hid in seen or (None if parent is None else parent['id'],signature) in forbidden:continue
        score,explain=priority(model,graph,history,policy,parent)
        pool[hid]={'id':hid,'graph':graph,'parent':None if parent is None else parent['id'],
          'edits':edits,'edit_signature':list(signature),'priority':score,'estimate':explain,'independent_origin':independent}
    if len(pool)<count:raise RuntimeError('No untried structural proposals remain')
    remaining=sorted(pool.values(),key=lambda c:c['priority'],reverse=True);chosen=[]
    # A reserved Attention slot is a genuinely changed graph, never a seed sweep.
    for predicate in [lambda c:c['graph']['trunk']=='attention',lambda c:c['graph']['function_bank']=='independent',lambda c:c['independent_origin'] and c['graph']['trunk']!='attention']:
        eligible=[c for c in remaining if predicate(c)]
        if eligible and len(chosen)<count:
            c=eligible[0];chosen.append(c);remaining.remove(c)
    chosen+=remaining[:count-len(chosen)]
    return chosen,{'selection_owner':'local learned surrogate and replay-evolved policy',
      'round':round_id,'stall':stalled,'edit_budget':edit_budget,'candidate_pool':len(pool),'noise_floor_wmape':1e-4,
      'surrogate':model.record(),'policy':policy,'proposals':chosen,'best_observed_search_wmape':best,
      'outer_or_audit_metrics_available':False,'arbitrary_source_code_generation':False,'dsl_components':DOMAINS,
      'failure_memory_scope':'exact parent graph plus edit signature; not a global component blacklist',
      'human_contribution':'independent-function primitive; its combinations and scheduling are chosen by the learned model'}

def diagnose(child,parent,pred,y):
    if parent is None:return {'gain_vs_parent':None,'rejected_edit':False,'noise_band':None}
    diff=np.abs(y-parent['prediction'])-np.abs(y-pred);rng=np.random.default_rng(903)
    samples=diff[rng.integers(len(y),size=(200,len(y)))].mean(1)/np.mean(np.abs(y))
    gain=float(diff.sum()/np.abs(y).sum());lo,hi=np.quantile(samples,[.1,.9])
    return {'gain_vs_parent':gain,'noise_band':[float(lo),float(hi)],'rejected_edit':bool(hi<0),
      'paid_added_cost':bool(gain>1e-4 and (child['seconds']<=parent['seconds'] or gain>1e-4*child['seconds']/max(parent['seconds'],.1)))}
