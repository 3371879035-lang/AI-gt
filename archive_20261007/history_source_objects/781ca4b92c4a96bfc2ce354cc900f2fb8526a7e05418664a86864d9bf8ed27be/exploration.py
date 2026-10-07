"""Finite history-prefix policy mutations and observed-node serial replay.

No outcome prediction for unknown experiments. Replay compares already observed
chronological suffix nodes, not new worlds or a full Dream-RSI discovery tree.
Worker-second cost is a serial accounting proxy, never parallel wall time.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,os
import numpy as np
ROOT=Path(__file__).resolve().parent

def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
 tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(tmp,p)

def family(v):
 m=v['module']
 if 'warm' in m or m=='member_objective.py':return 'warm_expert_learning'
 if 'context' in m:return 'fit_context_learning'
 return m.removesuffix('.py')

def prefix_stats(prefix):
 groups={}
 for v in prefix:groups.setdefault(family(v),[]).append(v['score_delta_vs_same_local_parent'])
 return {k:dict(mean=float(np.mean(a)),best=float(max(a)),observed=len(a),
                all_nonpositive=bool(all(z<=0 for z in a)),fold_spread_not_standard_error=float(np.std(a))) for k,a in groups.items()}

def order_nodes(nodes,stats,policy):
 # Nodes' actual scores are not read here; only prefix statistics and identities.
 def key(v):
  f=family(v);s=stats.get(f);unseen=s is None
  if policy=='prefix_exploitation':return (s['mean'] if s else -1e9, -v['seed'])
  if policy=='protected_unseen':return (unseen,s['mean'] if s else 0.,v['fold'])
  if policy=='stall_escape':
   stalled=s is not None and s['observed']>=3 and s['all_nonpositive']
   return (not stalled,s['best'] if s else 0.,unseen,v['fold'])
  raise ValueError('Unknown finite policy')
 return sorted(nodes,key=key,reverse=True)

def replay(ordered,budget):
 # Integrate best positive *matched local* parent delta over worker cost.
 elapsed=0.;best=0.;area=0.;trace=[]
 for v in ordered:
  if elapsed>=budget:break
  cost=max(float(v['seconds']),1e-6)
  spend=min(cost,budget-elapsed);area+=best*spend;elapsed+=spend
  if spend==cost:
   best=max(best,float(v['score_delta_vs_same_local_parent']))
   trace.append(dict(job_id=v['job_id'],matched_local_best=best,worker_seconds=elapsed))
 if elapsed<budget:area+=best*(budget-elapsed)
 return dict(normalized_positive_best_area=area/budget,best_completed_parent_delta=best,
             budget_worker_seconds=budget,trace=trace,serial_cost_proxy_only=True)

def analyze(jobs):
 jobs=sorted(jobs,key=lambda v:v['finished_at'])
 if len(jobs)<6:return dict(status='insufficient actual history')
 cut=max(3,len(jobs)//2);prefix=jobs[:cut];suffix=jobs[cut:];stats=prefix_stats(prefix)
 budget=max(sum(max(float(v['seconds']),1e-6) for v in suffix)*.5,1e-6)
 mutations=[]
 for policy in ('prefix_exploitation','protected_unseen','stall_escape'):
  mutations.append(dict(policy=policy,**replay(order_nodes(suffix,stats,policy),budget)))
 # Actual suffix replay quality chooses a mutation, rather than a constant winner.
 ranked=sorted(mutations,key=lambda v:(v['normalized_positive_best_area'],v['best_completed_parent_delta'],v['policy']=='protected_unseen'),reverse=True)
 return dict(prefix_job_ids=[v['job_id'] for v in prefix],suffix_job_ids=[v['job_id'] for v in suffix],
  prefix_family_statistics=stats,policy_mutation_replays=mutations,selected_policy=ranked[0]['policy'],
  selection_reason='Observed suffix positive-gain area within half recorded serial worker budget; ordering only uses chronological prefix family feedback. Exact ties protect unseen mechanisms.',
  protected_novel_mechanism_budget_fraction=.4,
  planned_branch_budgets=dict(new_structural_mechanisms=.4,local_positive_mechanism_deepening=.4,independent_modeling_origin=.2),
  constraints=dict(no_official_rewards=True,no_unknown_node_scores=True,recorded_cost_not_parallel_walltime=True,
   reused_historical_dev_not_independent_holdout=True,source_edits_by_Codex_not_executor=True),
  full_paper_implementation=False,finite_handwritten_policy_space=True)

def update():
 jobs=[json.loads(p.read_text('utf-8')) for p in (ROOT/'results').glob('*.json')]
 exclusions=json.loads((ROOT/'EVIDENCE_EXCLUSIONS.json').read_text('utf-8')) if (ROOT/'EVIDENCE_EXCLUSIONS.json').exists() else {'excluded_jobs':{}}
 excluded=exclusions['excluded_jobs']
 eligible=[j for j in jobs if j['job_id'] not in excluded]
 state=analyze(eligible)
 state['invalid_evidence_excluded_job_ids']=sorted(j['job_id'] for j in jobs if j['job_id'] in excluded)
 state['excluded_numeric_records_preserved']=True
 if state.get('status'):return state
 stamp=datetime.now(timezone.utc).isoformat();state['time']=stamp
 save(ROOT/'POLICY_STATE.json',state);save(ROOT/'policy_history'/(stamp.replace(':','-')+'.json'),state)
 return dict(status='updated',prefix=len(state['prefix_job_ids']),suffix=len(state['suffix_job_ids']),selected_policy=state['selected_policy'],
             replay_scores={v['policy']:v['normalized_positive_best_area'] for v in state['policy_mutation_replays']})
if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('action',choices=['update']);parser.parse_args();print(json.dumps(update()))
