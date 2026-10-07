"""Compact existing own-inner factorial metrics; never opens truth packets."""
from pathlib import Path
import json,hashlib,itertools
ROOT=Path(__file__).resolve().parents[1]/'representation_recovery_v1'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
s=read(ROOT/'SESSION.json');state=read(ROOT/'STATE.json');chains=[];points={};control=[]
for sid,row in state['jobs'].items():
    if not row.get('last_result'):continue
    r=read(row['last_result']);lm=read(Path(row['last_result']).parent/'INNER_METRIC.json');bm=read(row['best_metric_receipt'])
    assert sha(row['best_source_result'])==row['best_source_RESULT_sha256'] and sha(row['best_metric_receipt'])==row['best_metric_sha256']
    key=(r['fold'],r['config']['id']);points[key]={}
    for p in sorted((ROOT/'results').glob(sid+'__to*/INNER_METRIC.json')):
        m=read(p);w=read(p.parent/'RESULT.json');cs=read(p.parent/'CURVES.json')
        assert sha(p.parent/'RESULT.json')==m['worker_RESULT_sha256'] and sha(p.parent/'CURVES.json')==w['curves_sha256']
        assert w['sources']==s['sources'] and w['completed_steps']==m['completed_steps']
        points[key][m['completed_steps']]=dict(FIT=cs[-1]['training'],inner=m['metrics'],metric_sha256=sha(p),source_RESULT_sha256=sha(p.parent/'RESULT.json'))
    chains.append(dict(chain=sid,fold=r['fold'],config=r['config'],status_at_snapshot=row['status'],observed_steps=row['completed_steps'],best_steps=row['best_steps'],
        latest_FIT=r['latest_fit_metrics'],latest_inner=lm['metrics'],best_inner=bm['metrics'],
        latest_vs_best_combined=lm['metrics']['score']-bm['metrics']['score'],
        best_vs_registered_controls={c['kind']:c['candidate_combined_delta'] for c in bm['matched_actual_controls']},
        best_vs_actual_registered_strong=bm['metrics']['score']-bm['strongest_registered_own_inner_control']['metrics']['score'],
        last_decision=row.get('last_decision'),last_adjacent=row.get('last_adjacent'),last_vs_prior_incumbent=row.get('last_vs_prior_incumbent'),
        best_source_RESULT_sha256=row['best_source_RESULT_sha256'],best_metric_sha256=row['best_metric_sha256']))
for ref in s['control_refs']:
    assert sha(ref['curves'])==ref['curves_sha256'] and sha(ref['result'])==ref['result_sha256']
    curves=read(ref['curves']);key=(ref['fold'],ref['config']['id']);points[key]={}
    for c in curves:
        assert c['step']<=14336
        points[key][c['step']]=dict(FIT=c['training'],inner=c['selection'],curves_sha256=ref['curves_sha256'])
    control.append(dict(fold=ref['fold'],role='actual_absolute_support_label_no_bypass',budget_scope='actual historical checkpoints only through14336',curves_sha256=ref['curves_sha256']))
pairs=[]
roles=[('R_abs1_bypass0','R_abs1_bypass1','bypass_at_absolute_support'),('R_abs0_bypass0','R_abs0_bypass1','bypass_at_residual_support'),
       ('R_abs1_bypass0','R_abs0_bypass0','residual_support_without_bypass'),('R_abs1_bypass1','R_abs0_bypass1','residual_support_with_bypass')]
for fold in ('dev0','dev1','dev2'):
    for a,b,effect in roles:
        pa,pb=points.get((fold,a),{}),points.get((fold,b),{})
        for step in sorted(pa.keys()&pb.keys()):
            pairs.append(dict(fold=fold,step=step,from_role=a,to_role=b,declared_factor=effect,
                FIT_combined_delta=pb[step]['FIT']['score']-pa[step]['FIT']['score'],
                own_inner_combined_delta=pb[step]['inner']['score']-pa[step]['inner']['score'],
                own_inner_Time_WMAPE_delta=pb[step]['inner']['wmape_time']-pa[step]['inner']['wmape_time'],
                same_checkpoint=True,samefold=True,conditional_dev_reuse=True))
out=ROOT/'recovery_root_review/PAIRED_CURVE_REVIEW.json';out.parent.mkdir(parents=True,exist_ok=True)
record=dict(status='partial_actual_saved_metric_factorial_review',STATE_sha256_at_read=sha(ROOT/'STATE.json'),SESSION_sha256=sha(ROOT/'SESSION.json'),
    chains=chains,actual_control_refs=control,paired_completed_checkpoint_metrics=pairs,
    actual_available_metric_points=sum(len(p) for p in points.values()),outer_truth_opened=False,own_inner_truth_packet_opened=False,
    optimizer_updates=0,source_mutated=False,new_training_started=False,
    interpretation=[
        'Enabled bypass roles change allocated active capacity; paired comparison cannot establish capacity-independent mechanism causality.',
        'Stopped chains reflect recorded confidence on actual adjacent/prior-best checkpoint loss, not parent-error variance.',
        'Residual/no-bypass has own-inner signals on dev0/dev2, while dev1 remains below the actual strong registered parent. Running chains are incomplete, not effect failures.',
        'All comparisons use existing same-fold checkpoints; historical absolute/off controls end at14336, so no later control curves were invented.',
        'A negative inner/selection endpoint does not isolate overfitting, optimizer inactivity, or a noise floor; independent source/artifact/forward review is separate.'
    ])
out.write_text(json.dumps(record,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
print(dict(chains=len(chains),paired_actual_checkpoints=len(pairs),outer_truth_opened=False,optimizer_updates=0))
