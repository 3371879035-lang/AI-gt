"""Bind the first dual-MAP outcome and its exact same-source Time-only arm."""
from pathlib import Path
from datetime import datetime,timezone
import json
import numpy as np
from controller import save
from review_interaction_gp_partial import digest,optimizer_summary
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_16D.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    p=ROOT/'results/E267_DualLaplaceKernelMAP__dev0.json';v=json.loads(p.read_text('utf8'))
    if v['status']!='completed':raise ValueError('Incomplete actual dual result')
    cp=Path(v['curves_path']);c=json.loads(cp.read_text('utf8'));traces=[]
    for stage in ('selection','refit'):
        for row in c[stage]:
            for a in row['laplace_map_traces']:
                t=a['trace'];traces.append(dict(stage=stage,target=a['target'],first_iterations=t[:2],
                    last_iterations=t[-6:],kernel_theta=a['covariance_parameters_unchanged']))
    contrasts=[]
    for eid in ('E266_TimeLaplaceKernelMAP','E262_UncenteredRoughControl'):
        bp=ROOT/'results'/f'{eid}__dev0.json';b=json.loads(bp.read_text('utf8'))
        for key in ('dataset_sha256','protocol_sha256','parent_recipe_hash','seed'):
            if v[key]!=b[key]:raise ValueError('Unmatched inference control')
        a=np.load(ROOT/'artifacts'/v['job_id']/'predictions.npz');old=np.load(ROOT/'artifacts'/b['job_id']/'predictions.npz')
        if not np.array_equal(a['valid_idx'],old['valid_idx']):raise ValueError('Query identity differs')
        if eid.startswith('E266') and not np.array_equal(a['pred'][:,1],old['pred'][:,1]):
            raise ValueError('Dual inference changed Time-only Time column')
        contrasts.append(dict(control=eid,input_sha256=digest(bp),delta=v['metrics']['score']-b['metrics']['score'],
            iron_contribution=50*(b['metrics']['wmape_iron']-v['metrics']['wmape_iron']),
            time_contribution=50*(b['metrics']['wmape_time']-v['metrics']['wmape_time']),
            mean_absolute_output_motion=np.abs(a['pred']-old['pred']).mean(0).tolist()))
    review=dict(time=datetime.now(timezone.utc).isoformat(),batch=16,
        status='PARTIAL: four of six read; dualdev1/dev2 unfinished at inspection',
        earlier_review_sha256=digest(ROOT/'REVIEW_16C.json'),
        observed=[dict(job_id=v['job_id'],source_hash=v['source_hash'],result_sha256=digest(p),curves_sha256=digest(cp),
            metrics=v['metrics'],train_metrics=v['train_metrics'],selection_metrics=v['selection_metrics'],parent_metrics=v['parent_metrics'],
            delta=v['score_delta_vs_same_local_parent'],dataset_sha256=v['dataset_sha256'],protocol_sha256=v['protocol_sha256'],
            parent_recipe_hash=v['parent_recipe_hash'],geometry_optimization=optimizer_summary(c),actual_map_optimization=traces)],
        exact_inference_controls=contrasts,findings=[
            'Dualdev0 losesW07(-.226235) andGaussian(-.074337). AddingIronMAP toTimeMAP worsens another-.037241, while Time predictions remain bitwise equal. Both targets are worse than their Gaussian counterparts andW07.',
            'ActualIronADMM converges111/166 andTime180/174; objective decrease and train96.9278/query96.0181 do not establish useful transfer. All four geometry fits hit45; no continuation of unchanged noise/iteration/seed settings is justified by this fit-query gap.',
            'Already-frozen expert-representation/physicalOOF residual batch17 changes origin rather than continuing the raw logMAP estimator. Its effect is unknown and it will be compared with its own controls/W07. Remaining dual folds run normally without inferred outcomes or snapshot modifications.'
        ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,no_untouched_confirm=True))
    with dest.open('x',encoding='utf8') as f:json.dump(review,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    if v['job_id'] not in ledger:ledger.append(v['job_id'])
    save(ROOT/'reviewed_jobs.json',ledger);print(json.dumps(dict(reviewed=len(ledger),controls=contrasts)))

if __name__=='__main__':main()
