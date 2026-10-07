"""Review remaining actual GP controls and bind the next structural hypothesis."""
from pathlib import Path
from datetime import datetime, timezone
import json
from controller import save
from review_interaction_gp_partial import digest, optimizer_summary
ROOT = Path(__file__).resolve().parent

def main():
    destination=ROOT/'REVIEW_13B.json'
    if destination.exists():raise FileExistsError('Immutable review exists')
    observed=[];controls=[]
    for eid in ('E257_AllFieldInteractionGPControl','E258_LogTargetInteractionGP'):
        for fold in ('dev0','dev1','dev2'):
            path=ROOT/'results'/f'{eid}__{fold}.json';v=json.loads(path.read_text('utf-8'))
            if v['status']!='completed':raise ValueError('Unfinished evidence')
            cp=Path(v['curves_path']);curves=json.loads(cp.read_text('utf-8'))
            base=json.loads((ROOT/'results'/f'E255_TargetSchemaInteractionGP__{fold}.json').read_text('utf-8'))
            if any(v[k]!=base[k] for k in ('dataset_sha256','protocol_sha256','parent_recipe_hash')):raise ValueError('Unmatched control')
            observed.append(dict(job_id=v['job_id'],experiment_id=eid,fold=fold,
                result_sha256=digest(path),curves_sha256=digest(cp),source_hash=v['source_hash'],
                dataset_sha256=v['dataset_sha256'],protocol_sha256=v['protocol_sha256'],parent_recipe_hash=v['parent_recipe_hash'],
                delta=v['score_delta_vs_same_local_parent'],metrics=v['metrics'],parent_metrics=v['parent_metrics'],
                train_metrics=v['train_metrics'],selection_metrics=v['selection_metrics'],settings=v['selected_settings'],
                optimization=optimizer_summary(curves),same_checkpoint_steps=v['same_checkpoint_steps']))
            controls.append(dict(experiment_id=eid,fold=fold,score_difference_from_E255=v['metrics']['score']-base['metrics']['score'],
                iron_parent_delta=50*(v['parent_metrics']['wmape_iron']-v['metrics']['wmape_iron']),
                time_parent_delta=50*(v['parent_metrics']['wmape_time']-v['metrics']['wmape_time']),
                iron_metrics_equal_E255=v['metrics']['wmape_iron']==base['metrics']['wmape_iron']))
    review=dict(time=datetime.now(timezone.utc).isoformat(),batch=13,status='All twelve now complete; this records only six newly reviewed',
        earlier_partial_review_sha256=digest(ROOT/'REVIEW_13A.json'),observed=observed,controls=controls,
        findings=[
            'All-field covariance loses W07 by-.375579/-.300303/-.363462; the canonical Time mask improves it by+.045231/+.017437/+.025582 points with identical Iron metrics. Additional fields did not help this estimator on these reused folds.',
            'Log-target modeling improves the matched identity-link GP by+.071217/+.072374/+.115851 points, yet remains-.259130/-.210493/-.222029 below W07. This is a local target-link mechanism gain, not a submit-ready champion.',
            'Both targets still lose the matched parent. Log GP train96.59-96.65/query95.99-96.14 retains variance; lower fit marginal loss across transformed targets is not comparable evidence of accuracy because the target scale changed.',
            'All12 all-field target-stage fits hit45 iterations. Log GP converges only Time dev2 selection/refit (41/43 iterations); ten other fits hit45. Recent objective evaluations flatten on some Time fits. Retain the optimization limitation without claiming global convergence or invalidating these valid budget-limited outcomes.',
            'After all controls, change the covariance representation rather than sweep this failed recipe: fit-reference-centered normalized marginal kernels remove their constant feature mean before products, and less-smooth Matern3/2 marginal functions separately test an overly smooth function prior. Neither is trained yet at this review.',
        ],
        next_causal_change='Centered RBF interactions/additive control, centered Matern3/2 interactions and uncentered Matern3/2 control. Retain current-fit log link and canonical Time schema; same optimizer budget and local parents. Test centering and normalization derivatives, PSD, query/reference isolation, refit and exact serialization before freezing.',
        limitations=dict(LOCAL_ONLY=True,reused_development=True,no_untouched_confirm=True,official_scores_used=False,
            complete_paper_Dream_RSI_RRSI=False,finite_policy_not_arbitrary_self_code=True))
    with destination.open('x',encoding='utf-8') as out:json.dump(review,out,ensure_ascii=False,indent=2,allow_nan=False);out.write('\n')
    reviewed=json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8'))
    reviewed.extend(v['job_id'] for v in observed if v['job_id'] not in reviewed)
    save(ROOT/'reviewed_jobs.json',reviewed)
    print(json.dumps(dict(reviewed=len(reviewed),controls=controls)))

if __name__=='__main__':main()
