"""Bind the five outcomes newly available at the 08:00 Beijing check."""
from pathlib import Path
from datetime import datetime,timezone
import json
from controller import save
from review_interaction_gp_partial import digest,optimizer_summary
ROOT=Path(__file__).resolve().parent
KEYS=('E259_FitCenteredRBFInteractions__dev2',
      'E260_FitCenteredAdditiveControl__dev0',
      'E260_FitCenteredAdditiveControl__dev1',
      'E260_FitCenteredAdditiveControl__dev2',
      'E261_FitCenteredRoughInteractions__dev0')

def result(eid,fold):
    path=ROOT/'results'/f'{eid}__{fold}.json'
    return json.loads(path.read_text('utf-8')),path

def main():
    destination=ROOT/'REVIEW_14B.json'
    if destination.exists():raise FileExistsError('Immutable review exists')
    observed=[]
    for key in KEYS:
        path=ROOT/'results'/f'{key}.json';v=json.loads(path.read_text('utf-8'))
        if v['status']!='completed':raise ValueError('Cannot review unfinished outcome')
        cp=Path(v['curves_path']);curves=json.loads(cp.read_text('utf-8'))
        observed.append(dict(job_id=v['job_id'],experiment_id=v['experiment_id'],fold=v['fold'],
            result_sha256=digest(path),curves_sha256=digest(cp),source_hash=v['source_hash'],
            dataset_sha256=v['dataset_sha256'],protocol_sha256=v['protocol_sha256'],parent_recipe_hash=v['parent_recipe_hash'],
            delta=v['score_delta_vs_same_local_parent'],metrics=v['metrics'],parent_metrics=v['parent_metrics'],
            train_metrics=v['train_metrics'],selection_metrics=v['selection_metrics'],settings=v['selected_settings'],
            optimization=optimizer_summary(curves),same_checkpoint_steps=v['same_checkpoint_steps']))
    controls=[]
    for fold in ('dev0','dev1','dev2'):
        a,ap=result('E259_FitCenteredRBFInteractions',fold)
        b,bp=result('E260_FitCenteredAdditiveControl',fold)
        old,op=result('E258_LogTargetInteractionGP',fold)
        if any(a[k]!=b[k] or a[k]!=old[k] for k in ('dataset_sha256','protocol_sha256','parent_recipe_hash')):raise ValueError('Unmatched fold/control')
        controls.append(dict(fold=fold,interaction_minus_additive=a['metrics']['score']-b['metrics']['score'],
            centered_minus_historical_log_RBF=a['metrics']['score']-old['metrics']['score'],
            input_hashes=[digest(p) for p in (ap,bp,op)]))
    rough,rp=result('E261_FitCenteredRoughInteractions','dev0')
    smooth,sp=result('E259_FitCenteredRBFInteractions','dev0')
    rough_contrast=dict(fold='dev0',rough_minus_smooth=rough['metrics']['score']-smooth['metrics']['score'],
        rough_train_query_gap=rough['train_metrics']['score']-rough['metrics']['score'],
        smooth_train_query_gap=smooth['train_metrics']['score']-smooth['metrics']['score'],
        complete_rough_family=False)
    review=dict(time=datetime.now(timezone.utc).isoformat(),batch=14,status='PARTIAL: seven of twelve inspected in14A+14B; other rough folds and uncentered rough control unfinished at inspection',
        earlier_review_sha256=digest(ROOT/'REVIEW_14A.json'),observed=observed,controls=controls,rough_partial_contrast=rough_contrast,
        findings=[
            'Centered RBF interactions now lose W07 on all3 folds(-.328034/-.282534/-.360824) and lose historical uncentered log-RBF by-.068904/-.072041/-.138795. No unchanged centering/normalization or iteration/seed sweep is warranted.',
            'Interactions still improve centered additive-only by+1.352067/+1.336569/+1.471828 points. Additive train94.75-94.87/query94.48-94.73 indicates substantial underfit, especially Time; a control gain is not a champion gain.',
            'All six centered-RBF interaction Time stage optimizers converge(29-34 iterations) while Iron reaches45. Third-order variance hits its lower bound; this does not prove absent physical triple interactions. Converged negative Time evidence cannot be blamed solely on an insufficient iteration cap.',
            'Centered rough marginal on dev0 improves matching centered RBF by+.081851 point but still loses W07 by-.246183. Its train-query gap grows from.746714 to.811413; only one rough fold is available, so this is neither three-fold success nor a winning candidate.',
            'Five of six centered additive Time fits converge; dev1 outer refit hits45. Additive Iron converges on dev0 refit/dev2 selection only, otherwise hits45. Record actual termination rather than asserting all fits converged.',
            'The remaining frozen rough controls continue on the existing owned executor. Current future-peak memory admission cannot fit another3GB worker while preserving5GB; no foreign work is stopped. This short check does not wait for those outcomes.'
        ],
        next_causal_proposal=dict(status='NOT IMPLEMENTED OR QUEUED',
            inherited_from='REVIEW_14A conditional joint-latent/private covariance hypothesis',
            decision='Retire unchanged centered RBF after valid3/3 losses; finish the rough family control contrasts. If no winner emerges, change independent-output estimation to explicit shared-latent and private-function covariance, with diagonal-output mixing as a control.',
            why_distinct='Earlier sklearn multi-target shared-kernel fitting has shared input hyperparameters but no explicit cross-output block covariance. A separable identical-kernel model alone is insufficient; target-specific private components are required to test actual transfer.',
            boundary='Only both official current-fit targets enter shared latent estimation; unknown query targets are never provided. Fit-only log transform and target-specific fields stay bound to the current stage; no local or official receipt correction.',
            resource_and_validation='Estimate full2n by2n covariance/derivative working memory before dispatch; use peak reservation. Test PSD, analytic derivatives, zero-mixing reduction to independent targets, current-fit reference isolation, refit and exact serialization. Read remaining controls before implementing/freezing; no claimed success yet.'),
        limitations=dict(LOCAL_ONLY=True,reused_development=True,no_untouched_confirm=True,
            official_scores_used=False,complete_paper_Dream_RSI_RRSI=False))
    with destination.open('x',encoding='utf-8') as out:json.dump(review,out,ensure_ascii=False,indent=2,allow_nan=False);out.write('\n')
    reviewed=json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8'))
    reviewed.extend(row['job_id'] for row in observed if row['job_id'] not in reviewed)
    save(ROOT/'reviewed_jobs.json',reviewed)
    print(json.dumps(dict(reviewed=len(reviewed),controls=controls,rough_partial=rough_contrast)))

if __name__=='__main__':main()
