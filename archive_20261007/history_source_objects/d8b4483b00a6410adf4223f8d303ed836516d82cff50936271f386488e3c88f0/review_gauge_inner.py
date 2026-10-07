"""Aggregate actual v16 feedback and compare unchanged raw controls to v12."""
from pathlib import Path
import json,numpy as np
from datetime import datetime
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text('utf-8'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf-8')
r=ROOT/'gauge_context_v16';rows=[read(p) for p in sorted((r/'results').glob('*/RESULT.json'))]
if len(rows)!=24 or read(r/'REPORT.json')['status']!='GAUGE_CONTEXT_COMPLETED_NEEDS_SUPERVISOR':raise ValueError('Stage incomplete')
controls=[];curve_records=[];replays=[];changes=[]
for d in rows:
    fold=d['id'].split('_')[0]
    source=ROOT/('local_context_v12' if d['graph']['view']=='raw' else 'channel_context_v15')
    graph=dict(family=d['graph']['family'],target=d['graph']['target'],pc=True) if d['graph']['view']=='raw' else d['graph']
    matches=[p for p in (source/'results').glob(fold+'*/RESULT.json') if read(p)['graph']==graph]
    if len(matches)!=1:raise ValueError('Actual same-fold representation ancestor missing')
    old=read(matches[0]);changes.append(dict(job=d['id'],ancestor=str(matches[0]),delta_selected_vs_actual_ancestor=d['score_delta_vs_same_nested_T2']-old['score_delta_vs_same_nested_T2']))
    if d['graph']['view']=='raw':
        with np.load(matches[0].parent/'prediction.npz',allow_pickle=False) as a,np.load(r/'results'/d['id']/'prediction.npz',allow_pickle=False) as b:
            if not np.array_equal(a['prediction'],b['prediction']):raise ValueError('Raw prediction control changed')
        if any(d[k]!=old[k] for k in ('selected_steps','mix','search_wmape')):raise ValueError('Raw control choice changed')
        controls.append(dict(job=d['id'],actual_full_prediction_exact=True))
    elif d['graph']['target']=='residual':curve_records.append(dict(job=d['id'],graph=d['graph'],curves=d['curves']))
for p in (r/'controllers').glob('*POLICY_REPLAY.json'):
    d=read(p);replays.append(dict(file=str(p),learned_suffix=d['suffix_nonselecting_replay']['objective'],static_suffix=d['static_control']['objective'],same_max_budget=d['same_maximum_probe_budget'],equal_actual_exposure_not_claimed=True))
write(ROOT/'GAUGE_INNER_REVIEW.json',dict(completed=24,all_metrics_read=True,positive_vs_stronger=sum(d['score_delta_vs_same_inner_stronger_history']>0 for d in rows),actual_full_raw_controls=controls,representative_curves=curve_records,changes_vs_actual_local_representation_ancestor=changes,replays=replays,interpretation='Coordinate offsets removed by construction, but this has not closed the matched stronger gap. Product gain essentially unchanged in dev0, lower dev1/dev2; Attention improves dev1 but not dev0/dev2. No consistent mechanism benefit; do not continue gauge parameter/seed tuning.',reused_development=True,confirmation_not_opened=True,submission_candidate=False))
j=read(ROOT/'reviewed_jobs.json');j.update(latest_review='GAUGE_INNER_REVIEW.json',current_phase='gauge_outer_cache_preparation',last_checked=datetime.now().astimezone().isoformat())
if isinstance(j.get('reviewed_jobs'),list):
    for d in rows:
        key='gauge_context_v16/'+d['id']
        if key not in j['reviewed_jobs']:j['reviewed_jobs'].append(key)
write(ROOT/'reviewed_jobs.json',j)
print(json.dumps(dict(completed=24,full_controls_exact=len(controls),curves_read=len(curve_records),replays_read=len(replays),positive_vs_stronger=0)))
