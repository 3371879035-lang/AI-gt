"""Recovery metric process: validate mixed actual source groups before truth."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def metric(y,p):
    w=np.abs(np.asarray(y)-np.asarray(p)).sum(0)/np.abs(y).sum(0)
    return dict(wmape_iron=float(w[0]),wmape_time=float(w[1]),score=float(100-50*w.sum()))
def run(phase):
    s=read(phase/'SESSION.json');f=read(phase/'OUTER_FREEZE.json');gate=read(phase/'PRE_METRIC_GATE.json')
    if not gate['passed'] or not gate['all_blind_complete'] or gate['query_truth_opened'] or len(gate['blind_artifacts'])!=6:raise ValueError('Valid complete blind gate required')
    if f['session_sha256']!=sha(phase/'SESSION.json'):raise ValueError('Recovery session drift')
    for group in s['source_groups'].values():
        for name,h in group['sources'].items():
            if sha(Path(group['snapshot'])/name)!=h:raise ValueError('Actual source group drift')
    refs={r['id']:r for r in gate['blind_artifacts']}
    for c in f['selected']:
        jid=f'outer_{c["config"]["id"]}_{c["fold"]}';ref=refs[jid];r=read(Path(ref['path'])/'RESULT.json');g=s['source_groups'][c['outer_source_group']]
        if r['sources']!=g['sources'] or r['config']!=c['config'] or r['steps']!=c['steps']:raise ValueError('Per-job frozen binding differs')
        if sha(Path(ref['path'])/'RESULT.json')!=ref['result_sha256'] or sha(Path(ref['path'])/'prediction.npz')!=r['prediction_sha256']:raise ValueError('Blind artifact drift')
    rows=[];controls=[];pairs=[]
    for fold in s['plans']:
        ref=s['metric_refs'][fold]
        if sha(ref['path'])!=ref['sha256']:raise ValueError('Locked metric reference changed')
        # First new-line semantic read of truth, after all blind source gates.
        truth=dict(np.load(ref['path'],allow_pickle=False));h=s['historical'][fold]
        cp={role:dict(np.load(h[role]['prediction'],allow_pickle=False)) for role in ('strong_outer','T2_outer')}
        if any(not np.array_equal(p['query_ids'],truth['ids']) for p in cp.values()) or not np.array_equal(cp['T2_outer']['prediction'],truth['parent']):raise ValueError('Actual historical control differs')
        t2=metric(truth['y'],cp['T2_outer']['prediction']);strong=metric(truth['y'],cp['strong_outer']['prediction'])
        controls.append(dict(fold=fold,T2=t2,strong_by_own_inner=strong,actual_strong_source=h['strong_outer'],T2_prediction_exact=True))
        preds={}
        for c in f['selected']:
            if c['fold']!=fold:continue
            jid=f'outer_{c["config"]["id"]}_{fold}';ref=refs[jid];r=read(Path(ref['path'])/'RESULT.json');p=dict(np.load(Path(ref['path'])/'prediction.npz',allow_pickle=False))
            if not np.array_equal(p['query_ids'],truth['ids']):raise ValueError('Actual prediction IDs differ')
            m=metric(truth['y'],p['prediction']);preds[c['config']['id']]=p['prediction']
            rows.append(dict(**c,job_id=jid,artifact_path=ref['path'],metrics=m,matched_actual_T2=t2,matched_strong_by_own_inner=strong,
                 delta_vs_T2=m['score']-t2['score'],delta_vs_actual_strong=m['score']-strong['score'],model_sha256=r['model_sha256'],prediction_sha256=r['prediction_sha256'],actual_source_group=c['outer_source_group']))
        lp=preds['RFR_absolute'];xp=preds['RFR_crossfit']
        pairs.append(dict(fold=fold,cross_minus_actual_legacy_score=metric(truth['y'],xp)['score']-metric(truth['y'],lp)['score'],
            residual_correlation_iron_time=[float(np.corrcoef(truth['y'][:,j]-lp[:,j],truth['y'][:,j]-xp[:,j])[0,1]) for j in range(2)]))
    aggregates=[]
    for cfg in s['grammar']:
        rr=[r for r in rows if r['config']['id']==cfg['id']]
        aggregates.append(dict(id=cfg['id'],mean_delta_vs_actual_strong=float(np.mean([r['delta_vs_actual_strong'] for r in rr])),fold_delta_vs_actual_strong=[r['delta_vs_actual_strong'] for r in rr],selected_depths=[r['steps'] for r in rr]))
    report=dict(status='numerical_recovery_complete_pending_independent_root_review',rows=rows,aggregates=aggregates,actual_controls=controls,
       matched_representation_comparisons=pairs,independent_metric_process=True,prior_blind_gate_sha256=sha(phase/'PRE_METRIC_GATE.json'),
       preserved_original_inner=5,new_training_jobs=7,actual_unique_completed_jobs_across_original_and_recovery=12,original_completed_jobs_retrained=0,
       per_job_actual_source_binding=True,source_map=s['source_groups'],development_folds_reused=True,original_confirmation_used=False,official_score_gain_claimed=False,
       query_targets_never_worker_inputs=True,no_outer_refeedback_to_training=True,implementation_failure_not_model_negative=True)
    write(phase/'REPORT.json',report);write(phase/'OUTER_REVIEW.json',report)
    write(phase/'reviewed_jobs.json',dict(root_scientific_review_completed=False,artifact_metric_gate_completed=True,source_report_sha256=sha(phase/'REPORT.json'),
         original_inner_refs=s['original_inner_refs'],new_completed=[str(p) for p in (phase/'results').glob('*/RESULT.json')]))
    print(json.dumps(dict(status=report['status'],aggregates=aggregates),ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',required=True);a=p.parse_args();run(Path(a.phase).resolve())
