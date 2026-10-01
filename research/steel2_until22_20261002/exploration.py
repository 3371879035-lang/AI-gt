"""Limited observed-node replay for exploration policy; never invent outcomes.

A prefix fits ordering statistics, and a disjoint chronological suffix of the
already observed log evaluates alternative orderings. This is not an exact
parallel simulator or an independent/unseen scientific holdout.
"""
from pathlib import Path
from datetime import datetime,timezone
import argparse,json,os
import numpy as np

ROOT=Path(__file__).resolve().parent
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(tmp,p)

def update():
    jobs=[json.loads(p.read_text('utf-8')) for p in (ROOT/'results').glob('*.json')]
    jobs.sort(key=lambda v:v['finished_at'])
    if len(jobs)<6:return {'status':'insufficient actual history'}
    cutoff=max(3,len(jobs)//2);prefix=jobs[:cutoff];suffix=jobs[cutoff:]
    statistics={}
    for item in prefix:
        key=item['experiment_id'];statistics.setdefault(key,[]).append(item['score_delta_vs_same_local_parent'])
    rates={key:float(np.mean(values)) for key,values in statistics.items()}
    # Mutations concern experiment scheduling, not model hyperparameters. Every
    # unobserved family receives protected exploration priority rather than a
    # fabricated predicted performance or rejection based on the champion.
    policies={
      'observed_exploitation':sorted(suffix,key=lambda x:rates.get(x['experiment_id'],float('-inf')),reverse=True),
      'protected_unseen_then_learning':sorted(suffix,key=lambda x:(x['experiment_id'] not in rates,rates.get(x['experiment_id'],0.)),reverse=True),
      'observed_round_robin':sorted(suffix,key=lambda x:(x['fold'],x['experiment_id'])),
    }
    worlds=[]
    for name,ordered in policies.items():
        best=-100.;seconds=0.;trace=[]
        for item in ordered:
            best=max(best,item['score_delta_vs_same_local_parent']);seconds+=item['seconds']
            trace.append(dict(job_id=item['job_id'],observed_best_parent_delta=best,cumulative_recorded_worker_seconds=seconds))
        worlds.append(dict(policy=name,trace=trace,observed_node_replay_only=True))
    stamp=datetime.now(timezone.utc).isoformat();state=dict(time=stamp,prefix_job_ids=[x['job_id'] for x in prefix],
        suffix_job_ids=[x['job_id'] for x in suffix],prefix_mean_parent_delta=rates,policy_mutation_replays=worlds,
        selected_policy='protected_unseen_then_learning',selection_reason='Retain genuinely new structural budget after all completed initial families are negative; no requirement for a champion-compatible prediction',
        constraints=dict(no_official_rewards=True,no_unknown_node_scores=True,recorded_cost_not_parallel_walltime=True,
                         reused_historical_dev_not_independent_holdout=True,source_edits_by_Codex_not_executor=True),
        full_paper_implementation=False)
    save(ROOT/'POLICY_STATE.json',state)
    save(ROOT/'policy_history'/(stamp.replace(':','-')+'.json'),state)
    return dict(status='updated',prefix=len(prefix),suffix=len(suffix),selected_policy=state['selected_policy'])

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['update']);parser.parse_args();print(json.dumps(update()))
