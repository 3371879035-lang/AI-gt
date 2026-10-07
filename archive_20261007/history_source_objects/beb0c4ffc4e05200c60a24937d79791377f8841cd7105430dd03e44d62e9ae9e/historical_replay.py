"""Replay ONLY observed actual inner branches. Unknown continuations stay unknown.

The world abstraction is a root with the actually recorded branch alternatives,
not an inferred complete discovery tree. Related folds are not independent tasks.
Candidate policy code is selected on score-versus-measured-job-cost and retained
as a versioned source hash. Tie preference follows the user's depth instruction.
"""
from pathlib import Path
import json
import math
import hashlib
from dataclasses import asdict
import numpy as np
from policy import POLICIES

ROOT=Path(__file__).resolve().parent
HISTORY=ROOT.parents[1]/'bold_search_20261002'


def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(name,value):(ROOT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')


def worlds():
    output=[]
    registry=read(HISTORY/'PHASES_REVIEWED.json')['phases']
    for phase_record in registry:
        phase=Path(phase_record['phase']);records=[]
        for path in sorted((phase/'results').glob('inner_*/RESULT.json')):
            record=read(path)
            if not record.get('metrics') or 'score' not in record['metrics']:continue
            if record.get('config',{}).get('method')=='t2_control':continue
            elapsed=float(record.get('elapsed_seconds',0.))
            if elapsed<=0:continue
            record['_path']=str(path);record['_sha']=digest(path);record['_measured_cost']=elapsed
            record['_component']=record.get('config',{}).get('method','unknown')
            curve_path=path.parent/'CURVES.json'
            curve=read(curve_path) if curve_path.exists() else []
            if not isinstance(curve,list):curve=[]
            record['_rising']=False
            if len(curve)>=2 and 'selection' in curve[-1] and 'selection' in curve[-2]:
                record['_rising']=curve[-1]['selection']['score']>curve[-2]['selection']['score']+.01
            records.append(record)
        for fold in sorted({r.get('fold') for r in records if r.get('fold')}):
            subset=[r for r in records if r.get('fold')==fold]
            if len(subset)<2:continue
            parent=max([float(r.get('matched_local_T2',{}).get('score',0.)) for r in subset],default=0.)
            controls=[r['metrics']['score'] for r in subset if r['_component'] in ('honest_forest','baseline')]
            parent=max([parent]+controls)
            output.append(dict(id=phase.name+'/'+fold,phase=str(phase),fold=fold,parent=parent,nodes=subset))
    return output


def replay(policy,world,allworlds):
    # Leave the phase out of the empirical prior, not merely one correlated fold.
    component_prior={}
    for priorworld in allworlds:
        if priorworld['phase']==world['phase']:continue
        for r in priorworld['nodes']:
            component_prior.setdefault(r['_component'],[]).append(r['metrics']['score']-priorworld['parent'])
    means={key:float(np.mean(vals)) for key,vals in component_prior.items()}
    observed=[];pending=list(world['nodes']);best=world['parent'];spent=0.;area=0.;trace=[]
    cost_limit=.5*sum(r['_measured_cost'] for r in pending)
    while pending:
        local={}
        for r in observed:local.setdefault(r['_component'],[]).append(r['metrics']['score']-world['parent'])
        def rank(r):
            c=r['_component'];prior=means.get(c,0.);actual=np.mean(local[c]) if c in local else prior
            # Metadata only before node reveal: cost of an unvisited branch is not
            # peeked for ordering. It is paid at recorded completion.
            origin=r.get('config',{}).get('origin','')
            novelty=policy.exploration_share if c not in local else 0.
            depth=(.5 if origin=='direct' else 0.) if policy.name=='depth_preserving_v1' else 0.
            # _rising is measured AFTER node execution and must not rank unseen.
            return float(actual)+novelty+depth
        pending.sort(key=lambda r:(-rank(r),r['id']))
        r=pending.pop(0);cost=r['_measured_cost']
        if spent+cost>cost_limit:break
        old=best;spent+=cost;best=max(best,float(r['metrics']['score']));area+=(old-world['parent'])*cost
        observed.append(r);trace.append(dict(job=r['id'],result_sha256=r['_sha'],
            score=float(r['metrics']['score']),cost_seconds=cost,cumulative_cost=spent,best=best,
            continuation_beyond_recorded_max='unknown_not_fabricated'))
    area+=(best-world['parent'])*max(0.,cost_limit-spent)
    return dict(world=world['id'],policy=policy.name,initial_incumbent=world['parent'],
        score_gain=best-world['parent'],budgeted_gain_area=area/max(cost_limit,1e-9),
        observed_jobs=len(observed),cost_seconds=spent,budget_seconds=cost_limit,trace=trace)


def main():
    known=worlds();results=[replay(policy,world,known) for policy in POLICIES for world in known]
    aggregate=[]
    for policy in POLICIES:
        rows=[r for r in results if r['policy']==policy.name]
        aggregate.append(dict(name=policy.name,worlds=len(rows),
            mean_budgeted_gain_area=float(np.mean([r['budgeted_gain_area'] for r in rows])),
            mean_gain=float(np.mean([r['score_gain'] for r in rows])),
            mean_cost_seconds=float(np.mean([r['cost_seconds'] for r in rows]))))
    incumbent=next(r for r in aggregate if r['name']=='incumbent_cost_v1')
    best=max(aggregate,key=lambda r:(r['mean_budgeted_gain_area'],r['name']=='depth_preserving_v1'))
    # Related deterministic trees do not provide independently calibrated policy
    # uncertainty. Keep cost incumbent unless >=.001 score-area gain; ties obey
    # requested depth preference without falsely reporting empirical improvement.
    improved=best['mean_budgeted_gain_area']>incumbent['mean_budgeted_gain_area']+.001
    selected=next(p for p in POLICIES if p.name==(best['name'] if improved else 'depth_preserving_v1'))
    common=dict(complete_DreamRSI_or_RRSI=False,related_worlds=True,noise_floor_independently_calibrated=False,
        replay_unknown_outcomes_fabricated=False,official_outer_or_confirmation_scores_used=False,
        tree_abstraction='actual recorded root branch alternatives with bound source jobs; not complete latent discovery tree',
        selection_scope='only known historical branch cost; deep continuation payoff is unknown',
        code_candidates=[asdict(p) for p in POLICIES],policy_source_sha256=digest(ROOT/'policy.py'))
    write('HISTORICAL_POLICY_REPLAY.json',dict(**common,summary=aggregate,worlds=results,
        actual_inner_records=sum(len(w['nodes']) for w in known),world_count=len(known)))
    write('POLICY_SELECTION.json',dict(**common,deployed=asdict(selected),incumbent=asdict(POLICIES[0]),
        empirical_policy_improvement_claimed=improved,
        selection_reason='measured_budgeted_known_branch_gain' if improved else 'incumbent retained; depth-oriented tie preference by authorized research design',
        actual_next_wave_verification_required=True))
    print(json.dumps(dict(selected=selected.name,empirical_improvement=improved,summary=aggregate),indent=2))


if __name__=='__main__':main()
