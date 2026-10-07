"""Independent metric process: first verify blind gate, then read truth."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
from rfr_model import metric
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def write(p,d):Path(p).write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def run(phase):
    s=read(phase/'SESSION.json');f=read(phase/'OUTER_FREEZE.json');gate=read(phase/'PRE_METRIC_GATE.json')
    if not gate['passed'] or not gate['all_blind_complete'] or gate['query_truth_opened']:raise ValueError('Metric without valid prior blind gate')
    if len(gate['blind_artifacts'])!=6 or len(f['selected'])!=6:raise ValueError('Missing complete frozen6 blind refits')
    if f['session_sha256']!=sha(phase/'SESSION.json'):raise ValueError('Changed session before metric')
    for name,digest in s['sources'].items():
        if sha(Path(s['snapshot'])/name)!=digest:raise ValueError('Changed immutable source before metric')
    for c in f['selected']:
        out=phase/'results'/f'outer_{c["config"]["id"]}_{c["fold"]}';r=read(out/'RESULT.json')
        if sha(out/'prediction.npz')!=r['prediction_sha256'] or sha(out/'model.pkl')!=r['model_sha256'] or r['steps']!=c['steps'] or r['config']!=c['config']:raise ValueError('Changed blind artifact before metric')
    rows=[];controls=[]
    for fold in s['plans']:
        ref=s['metric_refs'][fold]
        if sha(ref['path'])!=ref['sha256']:raise ValueError('Changed locked outer metric reference')
        # This is the first semantic read of outer target truth in this new line.
        d=dict(np.load(ref['path'],allow_pickle=False));h=s['historical'][fold]
        cp={role:dict(np.load(h[role]['prediction'],allow_pickle=False)) for role in ('strong_outer','T2_outer')}
        if any(not np.array_equal(p['query_ids'],d['ids']) for p in cp.values()):raise ValueError('Historical metric IDs changed')
        if not np.array_equal(cp['T2_outer']['prediction'],d['parent']):raise ValueError('Historical actualT2 prediction differs')
        t2=metric(d['y'],cp['T2_outer']['prediction']);strong=metric(d['y'],cp['strong_outer']['prediction'])
        controls.append(dict(fold=fold,T2=t2,strong_by_own_inner=strong,strongest_own_inner_source=h['strongest_by_actual_own_inner'],
                             source_outer_job=h['strong_outer']['id'],source_outer_result=h['strong_outer']['result'],
                             source_outer_result_sha256=h['strong_outer']['result_sha256'],T2_prediction_exact=True))
        for c in f['selected']:
            if c['fold']!=fold:continue
            out=phase/'results'/f'outer_{c["config"]["id"]}_{fold}';r=read(out/'RESULT.json');p=dict(np.load(out/'prediction.npz',allow_pickle=False))
            if not np.array_equal(p['query_ids'],d['ids']):raise ValueError('New outer metric IDs mismatch')
            m=metric(d['y'],p['prediction'])
            rows.append(dict(**c,job_id=r['id'],metrics=m,matched_actual_T2=t2,matched_strong_by_own_inner=strong,
                  delta_vs_T2=m['score']-t2['score'],delta_vs_actual_strong=m['score']-strong['score'],
                  model_sha256=r['model_sha256'],prediction_sha256=r['prediction_sha256']))
    aggregates=[]
    for cfg in s['grammar']:
        rr=[row for row in rows if row['config']['id']==cfg['id']]
        aggregates.append(dict(id=cfg['id'],mean_delta_vs_actual_strong=float(np.mean([r['delta_vs_actual_strong'] for r in rr])),
           fold_delta_vs_actual_strong=[r['delta_vs_actual_strong'] for r in rr],mean_delta_vs_T2=float(np.mean([r['delta_vs_T2'] for r in rr])),
           selected_depths=[r['steps'] for r in rr]))
    pairs=[]
    for fold in s['plans']:
        legacy=next(r for r in rows if r['fold']==fold and r['config']['id']=='RFR_absolute')
        cross=next(r for r in rows if r['fold']==fold and r['config']['id']=='RFR_crossfit')
        truth=dict(np.load(s['metric_refs'][fold]['path'],allow_pickle=False))['y']
        lp=np.load(phase/'results'/legacy['job_id']/'prediction.npz',allow_pickle=False)['prediction']
        cp=np.load(phase/'results'/cross['job_id']/'prediction.npz',allow_pickle=False)['prediction']
        corr=[float(np.corrcoef(truth[:,j]-lp[:,j],truth[:,j]-cp[:,j])[0,1]) for j in range(2)]
        pairs.append(dict(fold=fold,cross_minus_actual_legacy_score=cross['metrics']['score']-legacy['metrics']['score'],
                          residual_correlation_iron_time=corr,legacy_depth=legacy['steps'],cross_depth=cross['steps'],
                          not_pure_same_depth_causal_contrast=legacy['steps']!=cross['steps']))
    report=dict(status='finite_complete_pending_root_scientific_review',rows=rows,aggregates=aggregates,actual_controls=controls,matched_representation_comparisons=pairs,
                independent_metric_process=True,prior_blind_gate_sha256=sha(phase/'PRE_METRIC_GATE.json'),
                development_folds_reused=True,original_confirmation_used=False,official_score_gain_claimed=False,
                outer_targets_never_worker_inputs=True,no_outer_refeedback_to_training=True,head_exclusion_not_end_to_end_honesty=True)
    write(phase/'OUTER_REVIEW.json',report);write(phase/'REPORT.json',report)
    write(phase/'reviewed_jobs.json',dict(root_scientific_review_completed=False,artifact_metric_gate_completed=True,
         completed_jobs=[read(p)['id'] for p in (phase/'results').glob('*/RESULT.json')],source_report_sha256=sha(phase/'REPORT.json')))
    print(json.dumps(dict(status=report['status'],aggregates=aggregates),ensure_ascii=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--phase',required=True);a=p.parse_args();run(Path(a.phase).resolve())
