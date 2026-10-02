"""Bind the second Time-MAP fold that finished during mechanism development."""
from pathlib import Path
from datetime import datetime,timezone
import json
import numpy as np
from controller import save
from review_interaction_gp_partial import digest,optimizer_summary
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_16B.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    p=ROOT/'results/E266_TimeLaplaceKernelMAP__dev1.json';v=json.loads(p.read_text('utf8'))
    if v['status']!='completed':raise ValueError('Unfinished actual MAP fold')
    cp=Path(v['curves_path']);c=json.loads(cp.read_text('utf8'));traces=[]
    for stage in ('selection','refit'):
        for row in c[stage]:
            for a in row['laplace_map_traces']:
                t=a['trace'];traces.append(dict(stage=stage,target=a['target'],inference=a['inference'],
                    first_iterations=t[:2],last_iterations=t[-6:],kernel_theta=a['covariance_parameters_unchanged']))
    bp=ROOT/'results/E262_UncenteredRoughControl__dev1.json';b=json.loads(bp.read_text('utf8'))
    for key in ('dataset_sha256','protocol_sha256','parent_recipe_hash','seed'):
        if v[key]!=b[key]:raise ValueError('Unmatched Gaussian control')
    actual=np.load(ROOT/'artifacts'/v['job_id']/'predictions.npz');base=np.load(ROOT/'artifacts'/b['job_id']/'predictions.npz')
    if not np.array_equal(actual['valid_idx'],base['valid_idx']) or not np.array_equal(actual['pred'][:,0],base['pred'][:,0]):
        raise ValueError('Time-only control changed query identity or Iron')
    review=dict(time=datetime.now(timezone.utc).isoformat(),batch=16,
        status='PARTIAL: two of six Time-MAP outcomes read; third fold and dual arm unfinished at inspection',
        earlier_review_sha256=digest(ROOT/'REVIEW_16A.json'),
        observed=[dict(job_id=v['job_id'],source_hash=v['source_hash'],result_sha256=digest(p),curves_sha256=digest(cp),
            metrics=v['metrics'],train_metrics=v['train_metrics'],selection_metrics=v['selection_metrics'],parent_metrics=v['parent_metrics'],
            delta=v['score_delta_vs_same_local_parent'],dataset_sha256=v['dataset_sha256'],protocol_sha256=v['protocol_sha256'],
            parent_recipe_hash=v['parent_recipe_hash'],geometry_optimization=optimizer_summary(c),actual_map_optimization=traces)],
        exact_gaussian_contrast=dict(control_sha256=digest(bp),map_minus_gaussian=v['metrics']['score']-b['metrics']['score'],
            train_map_minus_gaussian=v['train_metrics']['score']-b['train_metrics']['score'],iron_predictions_bitwise_equal=True,
            time_mean_absolute_motion=float(np.abs(actual['pred'][:,1]-base['pred'][:,1]).mean())),
        findings=[
            'Second Time-MAP also loses W07(-.189247) and exactGaussian(-.052280); first fold was-.188994/-.037096. Both improve training while hurting query. Iron is bitwise unchanged in actual artifacts.',
            'ActualADMM converges149/188 with both residual tolerances, objectives3238.192->1175.636 and3962.057->1498.233. Time refit Gaussian geometry also converges36. Thus this fold negative is not explained by either optimizer cap. No rho/iterations/seed rotation follows.',
            'A new learned-representation/physical-OOF-residual origin is tested in separate source rather than continuing the raw direct log-MAP predictor. Its gain is unknown; unfinished old mechanism controls continue without inference or interruption.'
        ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,no_untouched_confirm=True))
    with dest.open('x',encoding='utf8') as f:json.dump(review,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    if v['job_id'] not in ledger:ledger.append(v['job_id'])
    save(ROOT/'reviewed_jobs.json',ledger);print(json.dumps(dict(reviewed=len(ledger),contrast=review['exact_gaussian_contrast'])))

if __name__=='__main__':main()
