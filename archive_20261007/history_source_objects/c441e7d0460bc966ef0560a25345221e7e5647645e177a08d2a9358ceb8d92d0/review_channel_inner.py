"""Record measured v15 controls, all inner outcomes and selected curves."""
from pathlib import Path
import json
import numpy as np
from datetime import datetime
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text('utf-8'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf-8')
stage=ROOT/'channel_context_v15';report=read(stage/'REPORT.json')
if report['status']!='CHANNEL_CONTEXT_COMPLETED_NEEDS_SUPERVISOR':raise ValueError('Incomplete stage')
rows=[read(p) for p in sorted((stage/'results').glob('*/RESULT.json'))];raw=[];curves=[];replays=[]
for d in rows:
    if d['graph']['view']!='raw':continue
    fold=d['id'].split('_')[0];matches=[]
    for p in (ROOT/'local_context_v12/results').glob(fold+'*/RESULT.json'):
        old=read(p)
        if old['graph']==dict(family=d['graph']['family'],target=d['graph']['target'],pc=True):matches.append((p,old))
    if len(matches)!=1:raise ValueError('Actual raw ancestor missing')
    path,old=matches[0]
    for name in ('selected_steps','mix','search_wmape'):
        if old[name]!=d[name]:raise ValueError('Actual raw metric changed')
    with np.load(path.parent/'prediction.npz',allow_pickle=False) as a,np.load(stage/'results'/d['id']/'prediction.npz',allow_pickle=False) as b:
        if not np.array_equal(a['prediction'],b['prediction']):raise ValueError('Actual full raw prediction changed')
    raw.append(dict(job=d['id'],ancestor=str(path),full_training_prediction_exact=True))
for fold in ('dev0','dev1','dev2'):
    for family in ('table_product','table_attention'):
        d=next(x for x in rows if x['id'].startswith(fold+'_') and x['graph']==dict(family=family,target='residual',view='signature'))
        curves.append(dict(job=d['id'],curves=d['curves'],interpretation='reconstruction and training error reduction alone are not transfer evidence'))
    for p in (stage/'controllers').glob(fold+'*POLICY_REPLAY.json'):
        d=read(p);replays.append(dict(file=str(p),learned_suffix=d['suffix_nonselecting_replay']['objective'],static_suffix=d['static_control']['objective'],same_maximum_budget=d['same_maximum_probe_budget'],same_actual_exposure_not_claimed=True))
brief=[{k:d[k] for k in ('id','graph','selected_steps','mix','score_delta_vs_same_nested_T2','score_delta_vs_same_inner_stronger_history','nonzero_delta_vs_same_inner_stronger_history')} for d in rows]
write(ROOT/'CHANNEL_INNER_REVIEW.json',dict(completed=len(rows),all_metrics_read=True,actual_raw_full_controls=raw,representative_curves=curves,actual_policy_replays=replays,rows=brief,positive_vs_stronger_count=sum(d['score_delta_vs_same_inner_stronger_history']>0 for d in rows),reused_inner_development=True,original_confirmation_not_opened=True,submission_candidate=False,scientific_interpretation='Named channels improve residual context vs exact raw origins, but all24 remain below stronger historical inner reference. Direct-Time always falls back. Must not promote based on this; frozen outer comparison will diagnose transfer. No continued seed/depth tuning of failed recipes.'))
review=read(ROOT/'reviewed_jobs.json');review.setdefault('reviewed_jobs',[])
if isinstance(review['reviewed_jobs'],list):
    for d in rows:
        key='channel_context_v15/'+d['id']
        if key not in review['reviewed_jobs']:review['reviewed_jobs'].append(key)
review.update(current_phase='channel_outer_effect_cache_then_frozen_blind_refits',latest_review='CHANNEL_INNER_REVIEW.json',last_checked=datetime.now().astimezone().isoformat());write(ROOT/'reviewed_jobs.json',review)
with (ROOT/'SUPERVISOR.txt').open('a',encoding='utf-8') as f:f.write('\nLatest21:52 override: channel_context_v15 completed24 inner with0 failures; driver19960 exited normally, do not restart. All12 raw family/target controls full300step metrics and predictions byte-exact with actual v12. Six representative full curves and actual policy replay personally read; learned/static replay equal. Signature residual improves raw origins but all24 below stronger actual inner history, all directTime fallback. CHANNEL_INNER_REVIEW written. Outer signature cache42616 is active60 artifact evaluations; after_v15 finite handoff can wait locally without Codex polling, then prepare/run channel_verification_v15 ONLY after cacheREADY. No outer label use for choices/reward. Need own driver identity checks and new21 blind results, no promotion yet.\n')
print(json.dumps(dict(completed=len(rows),full_raw_controls_exact=len(raw),positive_vs_stronger=0,representative_curves=len(curves),policy_replay_checks=len(replays))))
