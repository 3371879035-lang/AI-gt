"""Bind all five new outcomes and finish the actual batch14 comparisons."""
from pathlib import Path
from datetime import datetime,timezone
import json
from controller import save
from review_interaction_gp_partial import digest,optimizer_summary
ROOT=Path(__file__).resolve().parent
KEYS=('E261_FitCenteredRoughInteractions__dev1','E261_FitCenteredRoughInteractions__dev2',
      'E262_UncenteredRoughControl__dev0','E262_UncenteredRoughControl__dev1',
      'E262_UncenteredRoughControl__dev2')

def load(eid,fold):
    p=ROOT/'results'/f'{eid}__{fold}.json'
    return json.loads(p.read_text('utf-8')),p

def main():
    dest=ROOT/'REVIEW_14C.json'
    if dest.exists():raise FileExistsError('Immutable completed review exists')
    observed=[]
    for key in KEYS:
        p=ROOT/'results'/f'{key}.json';v=json.loads(p.read_text('utf-8'))
        if v['status']!='completed':raise ValueError('Unfinished result')
        cp=Path(v['curves_path']);curves=json.loads(cp.read_text('utf-8'))
        observed.append(dict(job_id=v['job_id'],experiment_id=v['experiment_id'],fold=v['fold'],
            result_sha256=digest(p),curves_sha256=digest(cp),source_hash=v['source_hash'],
            dataset_sha256=v['dataset_sha256'],protocol_sha256=v['protocol_sha256'],parent_recipe_hash=v['parent_recipe_hash'],
            delta=v['score_delta_vs_same_local_parent'],metrics=v['metrics'],parent_metrics=v['parent_metrics'],
            train_metrics=v['train_metrics'],selection_metrics=v['selection_metrics'],settings=v['selected_settings'],
            optimization=optimizer_summary(curves),same_checkpoint_steps=v['same_checkpoint_steps']))
    contrasts=[]
    for fold in ('dev0','dev1','dev2'):
        values=[load(eid,fold) for eid in ('E259_FitCenteredRBFInteractions',
              'E261_FitCenteredRoughInteractions','E262_UncenteredRoughControl','E258_LogTargetInteractionGP')]
        a,b,c,old=[v for v,p in values]
        for key in ('dataset_sha256','protocol_sha256','parent_recipe_hash'):
            if len({v[key] for v,p in values})!=1:raise ValueError('Unmatched control')
        contrasts.append(dict(fold=fold,rough_centered_minus_smooth_centered=b['metrics']['score']-a['metrics']['score'],
            raw_rough_minus_centered_rough=c['metrics']['score']-b['metrics']['score'],
            raw_rough_minus_historical_raw_log_RBF=c['metrics']['score']-old['metrics']['score'],
            raw_rough_parent_delta=c['score_delta_vs_same_local_parent'],
            raw_rough_train_query_gap=c['train_metrics']['score']-c['metrics']['score'],
            input_hashes=[digest(p) for v,p in values]))
    review=dict(time=datetime.now(timezone.utc).isoformat(),batch=14,status='COMPLETE: all12 actual results read across14A/14B/14C',
        earlier_reviews_sha256=[digest(ROOT/name) for name in ('REVIEW_14A.json','REVIEW_14B.json')],
        observed=observed,contrasts=contrasts,
        findings=[
            'All12 batch14 final predictors lose matched W07. Centered rough deltas-.246183/-.262107/-.297476; raw rough deltas-.151899/-.136967/-.132566. Control gains do not make a new champion candidate.',
            'Rough centered kernels improve centered RBF on3/3(+.081851/+.020427/+.063347), yet centered rough Time fits converge25-30 iterations and remain negative. Unchanged longer optimization or extra seeds is not the structural response.',
            'Removing marginal centering and its variance normalization improves rough-family control on3/3(+.094285/+.125141/+.164910). Raw rough improves historical raw log-RBF on3/3 as recorded in contrasts. Centering/normalization should not be retained simply for theoretical attractiveness.',
            'Raw rough train96.68-96.72/query96.09-96.21 still has a .48-.62 point gap. Both targets still lose W07. Field interaction representation has usable relative evidence but no parent-beating result.',
            'Centered rough Iron fits hit45, Time converges. Raw rough most target-stage fits hit45 but Time dev1 refit converges36; traces record true termination. Objective evaluations include trial points, not accepted-epoch validation curves.',
            'Fit residual target correlation and shared hyperparameters are insufficient to establish transfer. Earlier shared multi-target sklearn GP never learned an explicit cross-output covariance. A different estimation problem can test joint latent transfer with target-private functions, using diagonal mixing and correlated-observation controls.',
            'Saved files and test success prove only engineering consistency. These are repeatedly used development folds; no official score, untouched-world or broad optimality claim is made.'
        ],
        next_causal_proposal=dict(status='IMPLEMENTATION TESTED; FREEZE AND QUEUE NEXT',
            mechanism='Explicit shared-latent2x2 PSD mixing plus distinct private target covariances; diagonal-mixing and correlated-noise controls isolate function transfer from paired measurement noise.',
            tests='Eight numerical/protocol/isolation/reload contracts passed on synthetic engineering cases; effect on actual development is still unknown.',
            boundary='Both current-fit official targets may supervise joint estimation; no unknown query target enters transform, noise, kernel, posterior fitting or selection. No query white-noise identity term.'),
        limitations=dict(LOCAL_ONLY=True,reused_development=True,no_untouched_confirm=True,
            official_scores_used=False,complete_paper_Dream_RSI_RRSI=False))
    with dest.open('x',encoding='utf-8') as f:json.dump(review,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    reviewed=json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8'))
    reviewed.extend(v['job_id'] for v in observed if v['job_id'] not in reviewed)
    save(ROOT/'reviewed_jobs.json',reviewed)
    print(json.dumps(dict(reviewed=len(reviewed),contrasts=contrasts,
        final_rough_optimizer_summary=observed[-1]['optimization']),ensure_ascii=False))

if __name__=='__main__':main()
