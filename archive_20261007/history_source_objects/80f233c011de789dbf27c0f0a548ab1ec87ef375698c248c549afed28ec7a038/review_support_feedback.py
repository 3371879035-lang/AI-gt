"""Record complete real adaptation feedback; no outer reward used for search."""
from pathlib import Path
import json
from datetime import datetime
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text('utf-8'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf-8')
v=read(ROOT/'gauge_verification_v16/REPORT.json')
if len(v['results'])!=21 or not all(x['control_replays_byte_exact'] for x in v['results']):raise ValueError('Incomplete gauge controls')
write(ROOT/'GAUGE_OUTER_REVIEW.json',dict(status='completed_not_promotable',all21metrics_read=True,mean_deltas=v['mean_deltas'],results=v['results'],six_controls_exact=True,interpretation='Gauge normalization has not surpassed the stronger historical parent. Product average negative and positive third-fold member is raw predecessor, not evidence of new gauge effect. Winner average remains negative.',local_only=True,reused_development=True,confirmation_not_opened=True))
stage=ROOT/'support_adaptation_v17';rows=[read(p) for p in sorted((stage/'results').glob('*/RESULT.json'))]
if len(rows)!=24 or read(stage/'REPORT.json')['status']!='SUPPORT_ADAPTATION_COMPLETED_NEEDS_SUPERVISOR':raise ValueError('Incomplete adaptation stage')
pairs=[];curves=[];replays=[]
for fold in ('dev0','dev1','dev2'):
    for family in ('meta_product','meta_attention'):
        for target in ('residual','time'):
            a=next(d for d in rows if d['id'].startswith(fold+'_') and d['graph']==dict(family=family,target=target,adaptation='gradient'))
            b=next(d for d in rows if d['id'].startswith(fold+'_') and d['graph']==dict(family=family,target=target,adaptation='fixed'))
            pairs.append(dict(gradient_job=a['id'],fixed_job=b['id'],delta_vs_same_origin_fixed=a['score_delta_vs_same_nested_T2']-b['score_delta_vs_same_nested_T2'],delta_vs_actual_stronger=a['score_delta_vs_same_inner_stronger_history']))
            if target=='residual':curves.append(dict(job=a['id'],curves=a['curves']))
    for p in (stage/'controllers').glob(fold+'*POLICY_REPLAY.json'):
        d=read(p);replays.append(dict(file=str(p),learned_suffix=d['suffix_nonselecting_replay']['objective'],static_suffix=d['static_control']['objective'],same_max_budget=d['same_maximum_probe_budget'],equal_actual_exposure_not_claimed=True))
write(ROOT/'SUPPORT_INNER_REVIEW.json',dict(completed=24,all_metrics_read=True,rows=[{k:d[k] for k in ('id','graph','selected_steps','mix','score_delta_vs_same_nested_T2','score_delta_vs_same_inner_stronger_history','nonzero_delta_vs_same_inner_stronger_history')} for d in rows],same_origin_comparisons=pairs,representative_curves=curves,replays=replays,interpretation='Three real gradient steps lower support energy and update local head state, but only Product residual dev1/dev2 has small inner gain; no branch surpasses stronger history. Inner support fitting is not query generalization. No step-count/learning-rate/seed sweep of this failed recipe.',local_only=True,reused_development=True,confirmation_not_opened=True,no_new_submission=True))
j=read(ROOT/'reviewed_jobs.json');j.update(latest_review='SUPPORT_INNER_REVIEW.json',current_phase='support_verification_preparation',last_checked=datetime.now().astimezone().isoformat())
if isinstance(j.get('reviewed_jobs'),list):
    for d in rows:
        key='support_adaptation_v17/'+d['id']
        if key not in j['reviewed_jobs']:j['reviewed_jobs'].append(key)
    for d in v['results']:
        key='gauge_verification_v16/'+d['fold']+'_'+d['role']
        if key not in j['reviewed_jobs']:j['reviewed_jobs'].append(key)
write(ROOT/'reviewed_jobs.json',j)
print('Read/recorded24 adaptation outcomes,6curves,6replays and21 gauge outer outcomes')
