"""Complete Time-MAP evidence; dual-target inference remains a separate arm."""
from pathlib import Path
from datetime import datetime,timezone
import json
import numpy as np
from controller import save
from review_interaction_gp_partial import digest,optimizer_summary
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_16C.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    p=ROOT/'results/E266_TimeLaplaceKernelMAP__dev2.json';v=json.loads(p.read_text('utf8'))
    if v['status']!='completed':raise ValueError('Unfinished actual outcome')
    cp=Path(v['curves_path']);c=json.loads(cp.read_text('utf8'));traces=[];contrasts=[]
    for stage in ('selection','refit'):
        for row in c[stage]:
            for arm in row['laplace_map_traces']:
                t=arm['trace'];traces.append(dict(stage=stage,target=arm['target'],inference=arm['inference'],
                    first_iterations=t[:2],last_iterations=t[-6:],kernel_theta=arm['covariance_parameters_unchanged']))
    for fold in ('dev0','dev1','dev2'):
        paths=[ROOT/'results'/f'{eid}__{fold}.json' for eid in ('E266_TimeLaplaceKernelMAP','E262_UncenteredRoughControl')]
        a,b=[json.loads(q.read_text('utf8')) for q in paths]
        for key in ('dataset_sha256','protocol_sha256','parent_recipe_hash','seed'):
            if a[key]!=b[key]:raise ValueError('Unmatched Gaussian control')
        actual=np.load(ROOT/'artifacts'/a['job_id']/'predictions.npz');base=np.load(ROOT/'artifacts'/b['job_id']/'predictions.npz')
        if not np.array_equal(actual['valid_idx'],base['valid_idx']) or not np.array_equal(actual['pred'][:,0],base['pred'][:,0]):
            raise ValueError('Iron or query identity changed')
        contrasts.append(dict(fold=fold,input_hashes=[digest(q) for q in paths],
            delta_vs_W07=a['score_delta_vs_same_local_parent'],map_minus_gaussian=a['metrics']['score']-b['metrics']['score'],
            train_map_minus_gaussian=a['train_metrics']['score']-b['train_metrics']['score'],iron_predictions_bitwise_equal=True,
            time_mean_absolute_motion=float(np.abs(actual['pred'][:,1]-base['pred'][:,1]).mean())))
    review=dict(time=datetime.now(timezone.utc).isoformat(),batch=16,
        status='PARTIAL: all three Time-MAP folds read; dual-MAP mechanism arm unfinished at inspection',
        earlier_review_sha256=digest(ROOT/'REVIEW_16B.json'),
        observed=[dict(job_id=v['job_id'],source_hash=v['source_hash'],result_sha256=digest(p),curves_sha256=digest(cp),
            metrics=v['metrics'],train_metrics=v['train_metrics'],selection_metrics=v['selection_metrics'],parent_metrics=v['parent_metrics'],
            delta=v['score_delta_vs_same_local_parent'],dataset_sha256=v['dataset_sha256'],protocol_sha256=v['protocol_sha256'],
            parent_recipe_hash=v['parent_recipe_hash'],geometry_optimization=optimizer_summary(c),actual_map_optimization=traces)],
        exact_gaussian_controls=contrasts,findings=[
            'Time-MAP now losesW073/3(-.188994/-.189247/-.180676) and exactGaussian3/3(-.037096/-.052280/-.048110). All three train scores improve while queries worsen; actual Iron stays bitwise unchanged.',
            'Last ADMM converges156/139, objectives3048.579->1185.576 and3854.515->1502.877. Last Time Gaussian refit converges33 too. All six TimeADMM stages converge; unchanged Time-logLAD inference is retired without iteration, noise, scale or seed tuning.',
            'Batch17 source was causally frozen from earlier twofold review16B, not this later result. Its learned representation and physicalOOF residual origin are tested but effects remain unknown. Do not rewrite the earlier proposal with hindsight. Existing dual inference controls continue unchanged.'
        ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,no_untouched_confirm=True))
    with dest.open('x',encoding='utf8') as f:json.dump(review,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    if v['job_id'] not in ledger:ledger.append(v['job_id'])
    save(ROOT/'reviewed_jobs.json',ledger);print(json.dumps(dict(reviewed=len(ledger),controls=contrasts)))

if __name__=='__main__':main()
