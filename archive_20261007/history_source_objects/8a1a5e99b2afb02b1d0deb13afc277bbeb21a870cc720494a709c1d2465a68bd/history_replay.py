"""Replay real association54 + ordinary45 own-inner points, never unknown arms.

Reads existing saved normalized losses and independent own-inner metric receipts.
Does not open truth packets, predictions, models, outer metrics or an optimizer.
"""
from pathlib import Path
import copy
import datetime
import hashlib
import json
import numpy as np
from policy import RULES, paired_band, decide, priority, fit_feedback, POLICY_VERSION

BASE = Path(r'D:\AI+钢铁\research\overnight_breakthrough_20261003')
DEST = Path(__file__).resolve().parent
RUNG_GRID = [0,80,160,320,640,1280,2560,4096,6144,8192,10240,12288,14336,16384,20480,24576,28672,32768]

def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8-sig'))

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def write(p, value):
    Path(p).write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')

def load_history():
    chains = []
    bindings = []
    expected_counts = {'association':54, 'ordinary':45}
    for kind, name, prefix in [('association','context_association_risk_v1','inner_A_margin_association_'),
                               ('ordinary','representation_recovery_v1','inner_R_abs0_bypass0_')]:
        phase = BASE/name
        state = read(phase/'STATE.json')
        session = read(phase/'SESSION.json')
        count = 0
        bindings.append(dict(kind=kind, state_sha256=sha(phase/'STATE.json'), session_sha256=sha(phase/'SESSION.json'),
                             frozen_sources=session['sources']))
        for source, digest in session['sources'].items():
            require(sha(Path(session['snapshot'])/source)==digest, 'Original frozen history source')
        for chain_id, chain in state['jobs'].items():
            if not chain_id.startswith(prefix):
                continue
            require(chain['status']=='stop', 'Historical chain must be normally completed')
            points = []
            for result_path in sorted((phase/'results').glob(chain_id+'__to*/RESULT.json')):
                result = read(result_path)
                metric_path = result_path.with_name('INNER_METRIC.json')
                metric = read(metric_path)
                require(result['stage']=='inner' and result['fold']==chain['base_job']['fold'], 'Real samefold inner history')
                require(result['sources']==session['sources'], 'Actual historical source bound')
                require(metric['scope']=='own_inner_only_external_metric' and not metric['outer_truth_opened']
                        and not metric['official_feedback_used'], 'Actual metric-only own-inner scope')
                require(metric['worker_RESULT_sha256']==sha(result_path), 'Original metric/result hash')
                require(sha(metric['loss_path'])==metric['loss_sha256'], 'Saved normalized loss hash')
                loss = np.load(metric['loss_path'], allow_pickle=False)
                require('query_ids' in loss and 'normalized_loss' in loss, 'Original metric loss schema')
                values = loss['normalized_loss'].copy()
                ids = loss['query_ids'].copy()
                require(values.shape==(len(ids),2) and np.isfinite(values).all(), 'Actual finite normalized losses')
                score = float(100.-50.*values.mean(0).sum())
                require(abs(score-metric['metrics']['score'])<1e-10, 'Saved normalized losses match actual metric')
                require(int(result['completed_steps'])==int(metric['completed_steps']), 'Actual checkpoint budget')
                points.append(dict(step=int(result['completed_steps']), score=score, metrics=metric['metrics'],
                    loss=values, ids=ids, elapsed_seconds=float(result['elapsed_seconds']),
                    result_path=str(result_path), result_sha256=sha(result_path), metric_path=str(metric_path),
                    metric_sha256=sha(metric_path), loss_sha256=metric['loss_sha256'],
                    strong=metric['strongest_registered_own_inner_control']))
            points.sort(key=lambda p:p['step'])
            require(len(points)==chain['new_points'] and points[-1]['step']==chain['completed_steps'], 'Actual completed point count and terminal')
            require(points[0]['step']==0 and len({p['step'] for p in points})==len(points), 'Unique real observed rung prefix')
            require([p['step'] for p in points]==[r for r in RUNG_GRID if r<=points[-1]['step']], 'No missing observed prefix')
            for point in points:
                require(np.array_equal(point['ids'],points[0]['ids']), 'Actual same-ID checkpoint pairs')
            count += len(points)
            chains.append(dict(id=chain_id, kind=kind, fold=chain['base_job']['fold'], points=points,
                               base_job=chain['base_job'], observed_cap=points[-1]['step']))
        require(count==expected_counts[kind], 'Expected completed history point count '+kind)
    require(len(chains)==6, 'Three association + three actual ordinary chains')
    return chains, bindings

def update(row, point):
    previous = row.get('_last_point')
    prior_best = row.get('_best_point')
    row['completed_steps'] = point['step']
    row['latest_metrics'] = point['metrics']
    row['strongest_registered_own_inner_control'] = point['strong']
    if previous is not None:
        paired = paired_band(point['loss'], previous['loss'])
        row['last_adjacent'] = paired
        row['last_vs_prior_incumbent'] = paired_band(point['loss'], prior_best['loss'])
        row['feedback'].append(dict(paired, previous_steps=previous['step'], completed_steps=point['step'],
            RESULT_sha256=point['result_sha256'], INNER_METRIC_sha256=point['metric_sha256']))
        delta = point['step']-previous['step']
        row['seconds_per_step'] = point['elapsed_seconds']/max(1,delta)
    if prior_best is None or point['score']>prior_best['score']:
        row['_best_point'] = point
        row['best_metrics'] = point['metrics']
    row['_last_point'] = point

def replay(chains, rule, budget=None):
    policy = dict(selected_rule=rule, minimum_observation_steps=8192, maximum_steps=32768, minimum_gain=1e-4)
    rows = {c['id']:dict(base_job=c['base_job'],rungs=RUNG_GRID, completed_steps=-1, feedback=[],
                          seconds_per_step=.12, created_order=i, status='pending') for i,c in enumerate(chains)}
    lookup = {c['id']:c for c in chains}
    cost = 0.
    events = []
    exposure = []
    maximum = sum(p['elapsed_seconds'] for c in chains for p in c['points'])
    budget = maximum if budget is None else float(budget)
    model = fit_feedback(rows)
    while True:
        available = []
        for key,row in rows.items():
            if row['status']!='pending':
                continue
            decision = decide(row,1e12,policy)
            if decision['action']=='stop':
                row['status']='policy_stop'
                events.append(dict(chain=key,step=row['completed_steps'],action='stop',reason=decision['reason']))
                continue
            target = decision['target_steps']
            real = next((p for p in lookup[key]['points'] if p['step']==target),None)
            if real is None:
                row['status']='unobserved_next_checkpoint'
                events.append(dict(chain=key,step=row['completed_steps'],requested_step=target,
                    action='unobserved',reason='actual_history_censored; unknown score not fabricated'))
                continue
            if cost+real['elapsed_seconds']>budget+1e-8:
                continue
            available.append((priority(row,model,policy),-row['created_order'],key,real,decision))
        if not available:
            break
        _,_,key,point,decision = max(available,key=lambda v:(v[0],v[1]))
        update(rows[key],point)
        cost += point['elapsed_seconds']
        model = fit_feedback(rows)
        events.append(dict(chain=key,step=point['step'],action=decision['action'],reason=decision['reason'],
            elapsed_seconds=point['elapsed_seconds'],cumulative_seconds=cost,
            actual_RESULT_sha256=point['result_sha256'], actual_metric_sha256=point['metric_sha256']))
        incumbents = {fold:max(r['best_metrics']['score'] for r in rows.values()
                               if r['base_job']['fold']==fold and 'best_metrics' in r)
                      for fold in ('dev0','dev1','dev2') if any(r['base_job']['fold']==fold and 'best_metrics' in r for r in rows.values())}
        exposure.append(dict(cumulative_seconds=cost,own_inner_incumbents=incumbents))
    scores = {fold:max(r['best_metrics']['score'] for r in rows.values()
                      if r['base_job']['fold']==fold and 'best_metrics' in r)
              for fold in ('dev0','dev1','dev2') if any(r['base_job']['fold']==fold and 'best_metrics' in r for r in rows.values())}
    return dict(rule=rule,budget_seconds=budget,consumed_actual_seconds=cost,
        measured_points=sum(1 for e in events if 'actual_RESULT_sha256' in e),fold_incumbents=scores,
        terminal_states={k:dict(status=r['status'],completed_steps=r['completed_steps'],best_steps=r.get('_best_point',{}).get('step'),
                         selected_score=r.get('best_metrics',{}).get('score')) for k,r in rows.items()},
        actual_events=events,exposure_curve=exposure,feedback_model=model,
        unknown_observations=sum(e['action']=='unobserved' for e in events),
        elapsed_kind='Sum of actual completed worker segment durations; not simulated concurrent wall time')

def choose_policy(records):
    baseline=next(r for r in records if r['rule']=='static_observed')
    compatible=[]
    for record in records:
        if set(record['fold_incumbents'])!=set(baseline['fold_incumbents']):
            continue
        if all(record['fold_incumbents'][f]>=baseline['fold_incumbents'][f]-1e-10 for f in baseline['fold_incumbents']):
            compatible.append(record)
    # Rules are fixed before this replay. Preserve the baseline incumbent at
    # every related fold, then prefer less measured compute. A full tie uses a
    # stated fixed simplicity order, not a fabricated reward improvement.
    preference={'conditional_checkpoint':0,'static_observed':1,'conditional_two_declines':2}
    selected=min(compatible,key=lambda r:(round(r['consumed_actual_seconds'],8),preference[r['rule']]))
    equal=all(abs(selected['fold_incumbents'][f]-baseline['fold_incumbents'][f])<1e-10 for f in baseline['fold_incumbents'])
    saved=baseline['consumed_actual_seconds']-selected['consumed_actual_seconds']
    return dict(selected_rule=selected['rule'],minimum_observation_steps=8192,maximum_steps=32768,minimum_gain=1e-4,
        selection_kind='Observed maximum-exposure replay; preserve every actual fold incumbent, then actual worker-duration cost',
        predeclared_candidate_rules=list(RULES),predeclared_tie_preference=['conditional_checkpoint','static_observed','conditional_two_declines'],
        terminal_scores_equal_to_static=equal,actual_worker_seconds_saved=saved,
        policy_score_improvement_claimed=not equal,
        tie_used=equal and abs(saved)<1e-8,
        selected_mean_score=np.mean(list(selected['fold_incumbents'].values())).item(),
        static_mean_score=np.mean(list(baseline['fold_incumbents'].values())).item(),
        censoring_disclosed=True,unknown_outcomes_fabricated=False)

def main():
    chains,bindings=load_history()
    records=[replay(chains,rule) for rule in RULES]
    selection=choose_policy(records)
    maximum=sum(p['elapsed_seconds'] for c in chains for p in c['points'])
    # Fixed budget checkpoints only expose historical prefixes reachable under
    # each allocation. They do not invent a later result at a truncated cap.
    budget_views=[dict(fraction=f,records=[{k:v for k,v in replay(chains,rule,maximum*f).items()
         if k in ('rule','budget_seconds','consumed_actual_seconds','measured_points','fold_incumbents','unknown_observations')}
         for rule in RULES]) for f in (.25,.5,.75,1.)]
    private=dict(captured_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),historical_source_bindings=bindings,
        source_hashes={name:sha(DEST/name) for name in ('policy.py','history_replay.py')},
        actual_points=[dict(chain=c['id'],kind=c['kind'],fold=c['fold'],observed_cap=c['observed_cap'],
            points=[{k:p[k] for k in ('step','score','elapsed_seconds','result_path','result_sha256','metric_path','metric_sha256','loss_sha256')}
                    for p in c['points']]) for c in chains], replay=records,budget_views=budget_views,
        scope='Only actual own-inner metric/loss archives; no truth packets, predictions, saved models, outer metrics or optimizer',
        unknown_arm_scores_fabricated=False)
    write(DEST/'HISTORY_REPLAY_PRIVATE.json',private)
    public=dict(schema='rank_geometry_history_policy_replay_v1',version=POLICY_VERSION,
        historical_counts=dict(association_points=54,ordinary_points=45,total_points=99,folds=3,related_worlds=True),
        policy_source_sha256=sha(DEST/'policy.py'), replay_source_sha256=sha(DEST/'history_replay.py'),
        history_source_bindings=bindings,
        rules=[{k:v for k,v in r.items() if k not in ('actual_events','feedback_model','exposure_curve')} for r in records],
        budget_views=budget_views,selection=selection,
        limitations=['All worlds reuse related development folds; 99 points are not independent algorithms or trials.',
            'Ordinary histories are censored at10240/24576/32768; missing continuation outcomes stay unknown.',
            'Conditional row intervals are not seed/training uncertainty or calibrated irreducible noise.',
            'A strategy selected from these same histories is not independently validated.',
            'Equal terminal scores do not support a policy score improvement claim.',
            'Worker duration sums do not reproduce concurrent wall-clock scheduling or other process contention.'],
        per_row_data_or_predictions_published=False,official_or_outer_reward_used=False,optimizer_updates=0)
    write(DEST/'HISTORY_REPLAY_PUBLIC.json',public)
    selection.update(policy_source_sha256=sha(DEST/'policy.py'),history_replay_source_sha256=sha(DEST/'history_replay.py'),
        history_replay_public_sha256=sha(DEST/'HISTORY_REPLAY_PUBLIC.json'),
        history_state_sha256={x['kind']:x['state_sha256'] for x in bindings},
        history_metric_input_count=99,development_folds_reused=True,related_worlds=True,
        outer_or_official_feedback_used=False,original_confirmation_used=False,noise_floor_calibrated=False,
        runtime_required='Controller explicitly passes this immutable selection to decide/priority and records actual fit_feedback after each new own-inner point.')
    write(DEST/'HISTORY_POLICY_SELECTION.json',selection)
    print(json.dumps(dict(passed=True,selection=selection,records=[{k:r[k] for k in ('rule','consumed_actual_seconds','measured_points','fold_incumbents','unknown_observations')} for r in records]),ensure_ascii=False))

if __name__=='__main__':
    main()
