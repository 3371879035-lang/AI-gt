"""Read three new outcomes and exact functional/diagonal contrasts."""
from pathlib import Path
from datetime import datetime,timezone
import json
import numpy as np
from controller import save
from review_interaction_gp_partial import digest
ROOT=Path(__file__).resolve().parent
KEYS=('E263_JointLatentPrivateGP__dev2','E264_DiagonalLatentControl__dev0','E264_DiagonalLatentControl__dev1')

def main():
    dest=ROOT/'REVIEW_15B.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    observed=[]
    for key in KEYS:
        p=ROOT/'results'/f'{key}.json';v=json.loads(p.read_text('utf-8'))
        if v['status']!='completed':raise ValueError('Unfinished result')
        cp=Path(v['curves_path']);curves=json.loads(cp.read_text('utf-8'));stages=[]
        for stage in ('selection','refit'):
            for row in curves[stage]:
                trace=row['joint_optimizer_trace'];objectives=[z['log_marginal_loss'] for z in trace if 'log_marginal_loss' in z]
                statuses=[z for z in trace if 'optimizer_success' in z]
                if not objectives or len(statuses)!=1:raise ValueError('Incomplete trace')
                B=np.asarray(row['learned_shared_output_covariance'])
                stages.append(dict(stage=stage,first_objective=objectives[0],last_objective=objectives[-1],
                    last_five_objective_evaluations=objectives[-5:],optimizer_status=statuses[0],
                    learned_shared_output_covariance=B.tolist(),
                    shared_function_prior_correlation=float(B[0,1]/np.sqrt(B[0,0]*B[1,1])),
                    covariance_correlation_not_prediction_correlation=True,
                    learned_observation_covariance=row['learned_observation_covariance'],
                    joint_parameter_vector=row['joint_parameter_vector'],evaluations_not_accepted_iterations=True))
        observed.append(dict(job_id=v['job_id'],experiment_id=v['experiment_id'],fold=v['fold'],
            result_sha256=digest(p),curves_sha256=digest(cp),source_hash=v['source_hash'],
            dataset_sha256=v['dataset_sha256'],protocol_sha256=v['protocol_sha256'],parent_recipe_hash=v['parent_recipe_hash'],
            delta=v['score_delta_vs_same_local_parent'],metrics=v['metrics'],parent_metrics=v['parent_metrics'],
            train_metrics=v['train_metrics'],selection_metrics=v['selection_metrics'],settings=v['selected_settings'],
            actual_joint_optimization=stages,same_checkpoint_steps=v['same_checkpoint_steps']))
    controls=[]
    for fold in ('dev0','dev1'):
        paths=[ROOT/'results'/f'{eid}__{fold}.json' for eid in ('E263_JointLatentPrivateGP','E264_DiagonalLatentControl')]
        a,b=[json.loads(p.read_text('utf-8')) for p in paths]
        for key in ('dataset_sha256','protocol_sha256','parent_recipe_hash','source_hash','seed'):
            if a[key]!=b[key]:raise ValueError('Unmatched exact mechanism control')
        controls.append(dict(fold=fold,functional_minus_diagonal=a['metrics']['score']-b['metrics']['score'],
            iron_contribution=50*(b['metrics']['wmape_iron']-a['metrics']['wmape_iron']),
            time_contribution=50*(b['metrics']['wmape_time']-a['metrics']['wmape_time']),
            input_hashes=[digest(p) for p in paths]))
    review=dict(time=datetime.now(timezone.utc).isoformat(),batch=15,
        status='PARTIAL: five of nine read across15A/15B; all functional folds read, two exact diagonal controls read, noise controls pending',
        earlier_review_sha256=digest(ROOT/'REVIEW_15A.json'),observed=observed,exact_mechanism_controls=controls,
        findings=[
            'Functional coupling now loses matchedW07 on3/3(-.143002/-.166070/-.161648), with both targets worse on3/3. Six stage likelihood optimizers hit45 and shared Cholesky offdiagonal reaches+1.5. Do not repeat the same functional covariance or enlarge its bounds/iteration/seed budget.',
            'Exact functional-versus-diagonal contrasts are negative on both available folds(-.010592/-.038250), driven by Time(-.011875/-.035867 contribution). Iron is mixed(+.001283/-.002384). Active shared covariance and lower fit likelihood do not establish useful transfer.',
            'Diagonal controls also loseW07(-.132410/-.127820); all four stage fits hit45. Several shared diagonal variances reach4.0; this is a recorded bounded-fit limitation, not evidence for another amplitude sweep.',
            'The last diagonal and correlated-noise controls remain valid in-progress work and are not stopped or treated as failed. This partial review cannot pronounce their results. There is still no reliable candidate.',
            'Gaussian evidence and posterior mean have now failed in several controlled geometries despite relative kernel representation gains. Observation loss/inference is a different component worth changing. Heavy-tailed official residuals or a known generator are not proved by this evidence.',
            'The previously conditional supervision hypothesis is implemented separately as a fit-only Gaussian-geometry then Laplace-observation latent MAP estimator. Regularized log-target LAD is not exact physical WMAPE, full Laplace evidence or a posterior-median approximation. Seven focused contracts pass; accuracy is unknown.'
        ],
        next_proposal=dict(status='IMPLEMENTATION TESTED; FREEZE AND QUEUE SEPARATELY',
            mechanism='Keep current-fit rough distinct-field covariance/mean/noise unchanged, replace Gaussian latent inference with a convex regularized absolute-deviation MAP solved by ADMM. Contrast Time-only versus both-target inference, with exact historical Gaussian inference control.',
            why_no_wait_for_all_noise_controls='The completed3/3 functional losses and two exact Time-harming contrasts already warrant changing this failed mechanism. The new independent-output observation-loss contrast does not require declaring unfinished noise controls negative; they continue and remain separately reviewed.',
            verification='Closed-form diagonal solution; general-kernel primal/dual convergence and KKT; actual synthetic influence change; bitwise Gaussian control and preserved Iron for Time-only; fit/query/parent/selection isolation; refit/reload; domains/cancellation.',
            boundary='Covariance, noise scale, means and log transforms rebuilt on current fit only. No query target/official score defines ADMM coefficients or covariance. No prior deployment model is loaded.'),
        limitations=dict(LOCAL_ONLY=True,reused_development=True,no_untouched_confirm=True,
            official_scores_used=False,complete_paper_Dream_RSI_RRSI=False))
    with dest.open('x',encoding='utf-8') as f:json.dump(review,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    reviewed=json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8'))
    reviewed.extend(v['job_id'] for v in observed if v['job_id'] not in reviewed)
    save(ROOT/'reviewed_jobs.json',reviewed)
    print(json.dumps(dict(reviewed=len(reviewed),exact_controls=controls)))

if __name__=='__main__':main()
