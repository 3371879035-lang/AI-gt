"""Review only the two newly completed centered-GP folds; no extra training."""
from pathlib import Path
from datetime import datetime,timezone
import json
from controller import save
from review_interaction_gp_partial import digest,optimizer_summary
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_14A.json'
    if dest.exists():raise FileExistsError('Immutable partial review exists')
    observed=[];controls=[]
    for fold in ('dev0','dev1'):
        path=ROOT/'results'/f'E259_FitCenteredRBFInteractions__{fold}.json'
        v=json.loads(path.read_text('utf-8'))
        if v['status']!='completed':raise ValueError('Unfinished evidence')
        cp=Path(v['curves_path']);curves=json.loads(cp.read_text('utf-8'))
        base=json.loads((ROOT/'results'/f'E258_LogTargetInteractionGP__{fold}.json').read_text('utf-8'))
        if any(v[k]!=base[k] for k in ('dataset_sha256','protocol_sha256','parent_recipe_hash')):raise ValueError('Mismatched historical control')
        observed.append(dict(job_id=v['job_id'],experiment_id=v['experiment_id'],fold=fold,
            result_sha256=digest(path),curves_sha256=digest(cp),source_hash=v['source_hash'],
            dataset_sha256=v['dataset_sha256'],protocol_sha256=v['protocol_sha256'],
            parent_recipe_hash=v['parent_recipe_hash'],delta=v['score_delta_vs_same_local_parent'],
            metrics=v['metrics'],train_metrics=v['train_metrics'],selection_metrics=v['selection_metrics'],
            parent_metrics=v['parent_metrics'],settings=v['selected_settings'],
            optimization=optimizer_summary(curves),same_checkpoint_steps=v['same_checkpoint_steps']))
        controls.append(dict(fold=fold,
            centered_minus_historical_log_RBF= v['metrics']['score']-base['metrics']['score'],
            iron_parent_delta=50*(v['parent_metrics']['wmape_iron']-v['metrics']['wmape_iron']),
            time_parent_delta=50*(v['parent_metrics']['wmape_time']-v['metrics']['wmape_time']),
            same_fold_and_parent=True,historical_result_sha256=digest(ROOT/'results'/f'E258_LogTargetInteractionGP__{fold}.json')))
    review=dict(time=datetime.now(timezone.utc).isoformat(),batch=14,
        status='PARTIAL: two of twelve inspected; dev2 and additive/rough controls unfinished at inspection',
        observed=observed,controls=controls,
        findings=[
            'Centered-normalized RBF interaction deltas are-.328034/-.282534 against matched W07 on the two completed folds. Both targets lose the parent; train96.66/query95.92-96.07 retains a generalization gap.',
            'The same-fold historical uncentered log-RBF control is better by+.068904/+.072041 points. Centering plus fit-variance normalization does not improve these first two folds; it is not a superior candidate based on this partial evidence.',
            'All four inspected Time stage fits converge in29-34 iterations; all four Iron fits hit45. Third-order variance reaches its lower bound on all eight stages. These are actual marginal-likelihood outcomes, not proof that triple physical interactions are absent, and more iterations alone are not justified by the converged negative Time evidence.',
            'Centering each nominal equality field cancels its scalar mismatch-amplitude after variance normalization, so its lengthscale may be unidentifiable; a stable nominal lengthscale is expected, not evidence that spout was unused. Gram/gradient/reference contracts were tested before freeze.',
            'Keep the remaining frozen contrasts running; no result yet means neither success nor failure. Current3GB admission lacks space for another such worker while leaving5GB and reserving future peak. Do not stop foreign work or repeat this same seed/iteration recipe.'
        ],
        conditional_next_proposal=dict(status='NOT IMPLEMENTED OR QUEUED',
            mechanism='Joint latent covariance with target-specific private functions, rather than merely shared GP hyperparameters',
            motivation='Independent smooth-field predictors still lose both local targets; centering already converges for Time but has not solved the gap. The current interaction/centered models fit targets independently. Earlier gaussian_models.py shared_covariance fits a sklearn multi-target GP with shared input covariance, without an explicit cross-output block covariance. This leaves a distinct modeling question.',
            source_evidence=dict(path='gaussian_models.py',sha256=digest(ROOT/'gaussian_models.py')),
            design='A current-fit shared latent covariance times a positive-semidefinite2x2 target mixing matrix, plus separate target-private input covariances and observation noise. Contrast with diagonal mixing. All query predictions use fit inputs and both fit targets, never another unknown query target. Do not rely on separable identical-kernel transfer or presume fit residual correlation guarantees benefit.',
            contingent='Read the pending additive/rough controls before committing source or compute. No new seed/iteration grid; estimate full block-matrix memory and test fit/selection/query isolation and exact covariance derivatives before any freeze.',
            limitations='This is an untested hypothesis, not a claimed gain or implementation. Reused development stays reused; no official score is a reward.'),
        limitations=dict(LOCAL_ONLY=True,reused_development=True,no_untouched_confirm=True,
            official_scores_used=False,complete_paper_Dream_RSI_RRSI=False))
    with dest.open('x',encoding='utf-8') as out:json.dump(review,out,ensure_ascii=False,indent=2,allow_nan=False);out.write('\n')
    reviewed=json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8'))
    reviewed.extend(v['job_id'] for v in observed if v['job_id'] not in reviewed)
    save(ROOT/'reviewed_jobs.json',reviewed)
    print(json.dumps(dict(reviewed=len(reviewed),partial_runs=2,controls=controls)))

if __name__=='__main__':main()
