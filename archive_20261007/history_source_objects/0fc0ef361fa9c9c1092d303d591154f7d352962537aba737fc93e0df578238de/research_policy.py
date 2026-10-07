"""Actual queue allocation using only reviewed local prefix and explicit ancestry.

This is a small Dream-RSI/RRSI-inspired controller, not the full paper system.
The proposer is Codex; this code cannot write models or call model APIs.
"""
from collections import defaultdict
import json, math
from pathlib import Path

def load(path, default):
    try: return json.loads(Path(path).read_text('utf-8'))
    except FileNotFoundError: return default

def summarize(root, reviews=None):
    reviews=load(Path(root)/'REVIEW_LEDGER.json',[]) if reviews is None else reviews
    by_family=defaultdict(list)
    for r in reviews:
        if r.get('valid_evidence',False): by_family[r['family']].append(r)
    summary={}
    for family,items in by_family.items():
        # Result units are matched local development folds, not official scores.
        gains=[float(x.get('delta_vs_matched_parent',0)) for x in items]
        recent=items[-1]
        summary[family]=dict(observed=len(items),best_gain=max(gains),last_gain=gains[-1],
            stalled=sum(x.get('decision')=='reject_recipe' for x in items[-2:]),
            last_decision=recent['decision'],
            approved_depth=recent.get('decision') in ('mechanism_depth','promote_confirm'),
            banned_recipes=[x['recipe_hash'] for x in items if x.get('decision')=='reject_recipe'],
            seconds=sum(float(x.get('seconds',0)) for x in items))
    return summary

def rank_jobs(jobs, summary, launches):
    counts=defaultdict(int)
    for x in launches: counts[x['family']]+=1
    candidates=[]
    for j in jobs:
        s=summary.get(j['family'],{})
        if j.get('recipe_hash') in s.get('banned_recipes',[]): continue
        # Follow causal depth revisions before repeated baseline confirmations;
        # new mechanism families retain fair exploration access.
        stage={'diagnostic':4,'structural_child':5,'pilot':3,'confirmation':2}.get(j.get('stage'),1)
        if j.get('stage')=='confirmation' and not s.get('approved_depth',False): continue
        depth=2 if s.get('approved_depth') and j.get('stage') in ('diagnostic','structural_child') else 0
        cost=max(1.,float(j.get('estimated_seconds',600)))
        priority=stage+depth+1/(1+counts[j['family']])+0.2/math.sqrt(cost/600)
        candidates.append((priority,j))
    return [j for _,j in sorted(candidates,key=lambda x:(-x[0],x[1]['order']))]

def replay(root):
    """Report chronological prefix decisions, never impute unseen job outcomes."""
    rows=load(Path(root)/'REVIEW_LEDGER.json',[])
    result=[]
    for i,r in enumerate(rows):
        before=summarize(root,rows[:i])
        result.append(dict(step=i,review_id=r['review_id'],known_prior_reviews=i,
            family=r['family'],decision=r['decision'],prior_family_state=before.get(r['family']),
            outcome_available_only_after_step=True))
    return dict(prefix_replay=result,unseen_outcomes_simulated=False,
        official_scores_used=False,scope='recorded local reviews only; no fabricated discovery tree')
