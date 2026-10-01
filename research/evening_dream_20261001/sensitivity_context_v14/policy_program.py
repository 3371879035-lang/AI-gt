"""Evolvable branching/batching/stopping programs, real-tree replay only.

Bounded control-flow DSL compiled into actions. This is not the paper's
unreleased full LLM policy-code implementation, or free source-code synthesis.
"""
import copy,hashlib,itertools,json
import numpy as np
from sensitivity_context_model import DOMAINS,critic,DEFAULT

def identity(g):return hashlib.sha256(json.dumps(g,sort_keys=True).encode()).hexdigest()[:16]
def vector(g):
    # Stable hashed categorical descriptors work on legacy and new graph metadata.
    v=np.zeros(48)
    values=[f'{k}={g[k]}' for k in sorted(g)]
    values += [' & '.join(pair) for pair in itertools.combinations(values,2)]
    for token in values:
        h=int(hashlib.sha256(token.encode()).hexdigest()[:12],16);v[h%48]+=1 if h%2 else -1
    return v/max(1,np.sqrt(len(values)))
class Surrogate:
    def __init__(self,observed):
        rows=[r for r in observed if r.get('status')=='completed']
        self.n=len(rows);self.mean=0.;self.coef=np.zeros(48);self.cov=np.eye(48);self.sigma=.1
        if rows:
            x=np.array([vector(r['graph']) for r in rows]);y=np.array([r['utility'] for r in rows])
            self.mean=float(y.mean());self.cov=np.linalg.inv(x.T@x+np.eye(48))
            self.coef=self.cov@x.T@(y-self.mean);self.sigma=max(.01,float(np.std(y-self.mean-x@self.coef)))
    def estimate(self,g):
        v=vector(g);return float(self.mean+v@self.coef),float(self.sigma*np.sqrt(1+v@self.cov@v))
    def record(self):return {'samples':self.n,'mean':self.mean,'coefficients':self.coef.tolist(),'sigma':self.sigma}

BASE={'ranker':'optimistic','branch':'diverse','batch':'balanced','stop':'budget',
      'root_fraction':.35,'explore':.8,'novelty':.12,'cost':.002,'stall_limit':3}
PROGRAM_DOMAINS={'ranker':['optimistic','gain','novelty'],'branch':['best','diverse','repair'],
    'batch':['full','balanced','adaptive'],'stop':['budget','plateau'],
    'root_fraction':[.2,.5,.8],'explore':[.2,.8,1.5],'novelty':[.05,.2,.5],
    'cost':[0.,.002,.01],'stall_limit':[2,3,4]}
def validate_program(p):
    if set(p)!=set(BASE):raise ValueError('Undeclared policy instruction')
    if any(p[k] not in choices and p[k]!=BASE[k] for k,choices in PROGRAM_DOMAINS.items()):raise ValueError('Invalid policy instruction')

def branch_state(observed,parent):
    if parent is None:return 'unexplored_origin'
    branch=[h for h in observed if h['id']==parent or h.get('parent')==parent]
    completed=[h for h in branch if h.get('status')=='completed']
    if any(h.get('status')=='implementation_failure' for h in branch) and not completed:return 'repairable'
    if not completed:return 'underexplored'
    if len(completed)>=2 and max(h['utility'] for h in completed)<=0:return 'repeatedly_unpromising'
    return 'promising' if max(h['utility'] for h in completed)>0 else 'weak_underexplored'

def action(program,candidates,observed,slots,remaining,stall=0,seed=0,random_control=False):
    """No unseen result/score/curve is present in candidates; only graph metadata."""
    validate_program(program)
    if remaining<=0 or (program['stop']=='plateau' and stall>=program['stall_limit']):return []
    cap=min(slots,remaining,len(candidates))
    if program['batch']=='adaptive':cap=min(cap,2 if stall else max(1,(slots+1)//2))
    if program['batch']=='balanced':cap=min(cap,4)
    if cap<=0:return []
    model=Surrogate(observed);seen={identity(h['graph']) for h in observed};rng=np.random.default_rng(seed)
    ranked=[]
    for c in candidates:
        if set(c)-{'id','parent','graph','seconds_estimate','origin','edits'}:raise ValueError('Candidate outcome leaked to policy')
        mu,unc=model.estimate(c['graph']);novel=float(identity(c['graph']) not in seen)
        state=branch_state(observed,c.get('parent'))
        score=mu+program['explore']*unc+program['novelty']*novel-program['cost']*c.get('seconds_estimate',1)
        if program['ranker']=='gain':score=mu-program['cost']*c.get('seconds_estimate',1)
        elif program['ranker']=='novelty':score=program['novelty']*novel+program['explore']*unc+.1*mu
        if program['branch']=='best' and c.get('parent') is not None:
            ancestor=next((h for h in observed if h['id']==c['parent']),None)
            if ancestor:score+=.2*ancestor['utility']
        if program['branch']=='repair' and state=='repairable':score+=.25
        if state=='repeatedly_unpromising':score-=.1
        ranked.append((rng.random() if random_control else score,c))
    ranked.sort(key=lambda a:(a[0],a[1]['id']),reverse=True);chosen=[]
    if program['branch']=='diverse':
        used=set()
        for _,c in ranked:
            family=c['graph'].get('family',c['graph'].get('trunk'))
            if family not in used:chosen.append(c);used.add(family)
            if len(chosen)==cap:return chosen
    chosen += [c for _,c in ranked if c not in chosen][:cap-len(chosen)]
    return chosen

def replay(nodes,program,budget=8,slots=4,initial=None,random_control=False,seed=0):
    lookup={h['id']:h for h in nodes}
    if len(lookup)!=len(nodes):raise ValueError('Duplicate discovery node')
    if any(h.get('status') not in ('completed','implementation_failure') for h in nodes):raise ValueError('Unknown replay result')
    if any(h['status']=='completed' and ('utility' not in h or 'seconds' not in h) for h in nodes):raise ValueError('Invented or incomplete replay outcome')
    if any(h.get('parent') is not None and h['parent'] not in lookup for h in nodes):raise ValueError('Unknown replay edge')
    observed=copy.deepcopy(initial or []);seen={h['id'] for h in observed};best=max([h['utility'] for h in observed if h['status']=='completed'] or [-5.])
    trace=[];wall=0.;probes=0;stall=0;area=0.
    while probes<budget:
        ready=[{'id':h['id'],'parent':h.get('parent'),'graph':h['graph'],'seconds_estimate':1.} for h in nodes
               if h['id'] not in seen and (h.get('parent') is None or h['parent'] in seen)]
        picks=action(program,ready,observed,slots,budget-probes,stall,seed+probes,random_control)
        if not picks:break
        # Siblings' outcomes cannot affect other actions in the same batch.
        batch=[lookup[c['id']] for c in picks];before=best
        for h in batch:
            observed.append(copy.deepcopy(h));seen.add(h['id']);probes+=1
            if h['status']=='completed':best=max(best,h['utility'])
        wall+=max(h.get('seconds',0.) for h in batch);stall=stall+1 if best<=before+1e-5 else 0
        area+=best*len(batch);trace.append({'revealed_batch':[h['id'] for h in batch],'best_real_utility':best,'stall':stall})
    return {'objective':area/max(probes,1)-.002*wall-.005*probes,'best_utility':best,
            'trace':trace,'probes':probes,'parallel_wall_proxy':wall,'all_outcomes_real':True,'unseen_outcomes_simulated':False}

def evolve(history,previous,seed):
    """Chronological policy selection and non-selecting suffix replay check.

    These are correlated historical views, not independent scientific worlds.
    """
    rng=np.random.default_rng(seed);pool=[copy.deepcopy(previous),dict(BASE)]
    for _ in range(46):
        p=copy.deepcopy(previous)
        # Mutate discrete control flow, not just rank coefficients.
        for k in rng.choice(list(PROGRAM_DOMAINS),size=int(rng.integers(2,5)),replace=False):p[k]=rng.choice(PROGRAM_DOMAINS[k]).item()
        pool.append(p)
    cut=max(1,int(.6*len(history)));train=history[:cut]
    # Prefix contains all ancestors because real histories are append-only.
    budget=min(8,len(train));trials=[replay(train,p,budget) for p in pool]
    winner=max(range(len(pool)),key=lambda i:trials[i]['objective']);program=pool[winner]
    heldout_budget=min(8,len(history)-cut)
    checked=replay(history,program,heldout_budget,initial=train)
    static=replay(history,BASE,heldout_budget,initial=train)
    randoms=[replay(history,BASE,heldout_budget,initial=train,random_control=True,seed=seed+i) for i in range(12)]
    return program,{'winner':winner,'programs':len(pool),'training_objectives':[r['objective'] for r in trials],
        'winner_training':trials[winner],'suffix_nonselecting_replay':checked,'static_control':static,
        'random_control_mean':float(np.mean([r['objective'] for r in randoms])),
        'same_maximum_probe_budget':heldout_budget,'actual_probe_counts_may_differ_under_stop_policy':True,'suffix_used_to_select_program':False,
        'world_scope':'correlated chronological views of this fold only; not independent trees',
        'program':program,'free_source_code_generation':False}

def edit_budget(round_id,total,bmin=1,bmax=3):
    return int(np.ceil(bmin+(bmax-bmin)*.5*(1+np.cos(np.pi*round_id/max(total-1,1)))))

def propose(history,program,round_id,total,seed,slots=4):
    rng=np.random.default_rng(seed);seen={h['id'] for h in history};parents=[h for h in history if h['status']=='completed'];pool={}
    for _ in range(500):
        root=not parents or rng.random()<program['root_fraction'];parent=None if root else parents[int(rng.integers(len(parents)))]
        g=dict(DEFAULT_GRAPH if root else parent['graph']);edits=[]
        for k in rng.choice(list(DOMAINS),size=int(rng.integers(1,edit_budget(round_id,total)+1)),replace=False):
            old=g[k];g[k]=rng.choice([v for v in DOMAINS[k] if v!=old]).item();edits.append(f'{k}:{old}->{g[k]}')
        try:critic(g)
        except ValueError:continue
        hid=identity(g)
        if hid in seen:continue
        pool[hid]={'id':hid,'graph':g,'parent':None if root else parent['id'],'edits':edits,
                  'seconds_estimate':60 if g['family']=='posterior_attention' else 15,'origin':'model_composed_structure'}
    candidates=list(pool.values());stall=0
    if parents:
        recent=[h for h in parents if h.get('round')==round_id-1]
        stall=int(bool(recent) and max(h['utility'] for h in recent)<=0)
    selected=action(program,candidates,parents,slots,len(candidates),stall,seed)
    return selected,{'selection_owner':'fold-local learned surrogate plus executable branching/batching/stopping program',
        'policy':program,'stall':stall,'edit_budget':edit_budget(round_id,total),'surrogate':Surrogate(parents).record(),
        'candidate_count':len(pool),'proposals':selected,'no_outer_or_official_score':True}

DEFAULT_GRAPH=dict(DEFAULT)
