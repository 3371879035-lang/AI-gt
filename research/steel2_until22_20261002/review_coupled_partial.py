"""Bounded review of the two actual joint-output fits at09:00 Beijing."""
from pathlib import Path
from datetime import datetime,timezone
import json
import numpy as np
from controller import save
from review_interaction_gp_partial import digest
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_15A.json'
    if dest.exists():raise FileExistsError('Immutable review already recorded')
    observed=[];contrasts=[]
    for fold in ('dev0','dev1'):
        p=ROOT/'results'/f'E263_JointLatentPrivateGP__{fold}.json'
        v=json.loads(p.read_text('utf-8'))
        if v['status']!='completed':raise ValueError('Unfinished result')
        cp=Path(v['curves_path']);curves=json.loads(cp.read_text('utf-8'));stages=[]
        for stage in ('selection','refit'):
            for row in curves[stage]:
                trace=row['joint_optimizer_trace']
                losses=[z['log_marginal_loss'] for z in trace if 'log_marginal_loss' in z]
                statuses=[z for z in trace if 'optimizer_success' in z]
                if not losses or len(statuses)!=1:raise ValueError('Missing actual joint optimizer trace')
                B=np.asarray(row['learned_shared_output_covariance'],float)
                stages.append(dict(stage=stage,first_objective=losses[0],last_evaluated_objective=losses[-1],
                    last_five_objective_evaluations=losses[-5:],evaluations=len(losses),optimizer_status=statuses[0],
                    learned_shared_output_covariance=B.tolist(),
                    shared_function_prior_correlation=float(B[0,1]/np.sqrt(B[0,0]*B[1,1])),
                    covariance_correlation_not_prediction_correlation=True,
                    learned_observation_covariance=row['learned_observation_covariance'],
                    cholesky_offdiagonal_parameter=row['joint_parameter_vector'][-5],
                    cholesky_offdiagonal_hits_frozen_bound=abs(row['joint_parameter_vector'][-5]-1.5)<1e-8,
                    joint_parameter_vector=row['joint_parameter_vector'],fit_reference_rows=row['fit_reference_rows'],
                    evaluations_not_accepted_iterations=True,query_observation_correlation=row['query_observation_correlation']))
        observed.append(dict(job_id=v['job_id'],experiment_id=v['experiment_id'],fold=fold,
            source_hash=v['source_hash'],result_sha256=digest(p),curves_sha256=digest(cp),
            dataset_sha256=v['dataset_sha256'],protocol_sha256=v['protocol_sha256'],parent_recipe_hash=v['parent_recipe_hash'],
            delta=v['score_delta_vs_same_local_parent'],metrics=v['metrics'],parent_metrics=v['parent_metrics'],
            train_metrics=v['train_metrics'],selection_metrics=v['selection_metrics'],settings=v['selected_settings'],
            actual_joint_optimization=stages,same_checkpoint_steps=v['same_checkpoint_steps']))
        hp=ROOT/'results'/f'E262_UncenteredRoughControl__{fold}.json'
        old=json.loads(hp.read_text('utf-8'))
        for key in ('dataset_sha256','protocol_sha256','parent_recipe_hash'):
            if v[key]!=old[key]:raise ValueError('Historical comparator does not match')
        contrasts.append(dict(fold=fold,joint_minus_historical_independent_rough=v['metrics']['score']-old['metrics']['score'],
            train_query_gap=v['train_metrics']['score']-v['metrics']['score'],
            iron_score_delta_vs_W07=50*(v['parent_metrics']['wmape_iron']-v['metrics']['wmape_iron']),
            time_score_delta_vs_W07=50*(v['parent_metrics']['wmape_time']-v['metrics']['wmape_time']),
            exact_diagonal_mechanism_control_available=False,
            comparison_changes_shared_private_decomposition_as_well_as_coupling=True,
            input_hashes=[digest(p),digest(hp)]))
    review=dict(time=datetime.now(timezone.utc).isoformat(),batch=15,
        status='PARTIAL: two of nine completed/read; third functional fold and exact diagonal/noise controls still pending at inspection',
        observed=observed,historical_context_not_causal_isolation=contrasts,
        findings=[
            'Both completed functional-coupling models lose matched W07(-.143002/-.166070), and both Iron and Time lose their matching targets. Train96.7168/96.6930 versus query96.1013/96.1854 leaves .6155/.5076 gaps. There is no new reliable candidate.',
            'Against historical independent rough GP, joint decomposition is +.008897 ondev0 and-.029104 ondev1. This is mixed, not evidence of functional transfer by itself because shared/private decomposition also changed. E264 is the exact diagonal control and is unfinished.',
            'All four joint stage optimizers hit45 iterations. Their objective decreases from532.7-660.1 to negative54.8-115.8; this is fit-only likelihood optimization, not validation success or full convergence.',
            'Shared output covariance is active rather than zero: all four fitted Cholesky offdiagonal parameters reach+1.5. Strong fitted shared-function correlation is a covariance property, not proof of shared physical signal or prediction correlation. Do not simply widen bounds or repeat seed/iteration tuning.',
            'Diagonal observation noise is about .038-.041 in standardized-log units. The correlated-observation control is still pending; it must be read before attributing apparent latent coupling to function transfer rather than paired noise.',
            'The existing owned daemon already replaced the finished jobs with the third functional fold and first diagonal control. There is no fault or missing executor. Other AI files/processes are untouched; no additional waiting loop.'
        ],
        conditional_next_causal_proposal=dict(status='NOT IMPLEMENTED OR QUEUED',
            mechanism='Change Gaussian squared-error observation inference to robust fit-only likelihood or regularized conditional-median inference, holding the useful rough interaction representation and an exact Gaussian mechanism control.',
            cause='Likelihood improves but the two observed WMAPE results stay below W07; train-query gaps remain, and strong fitted mixing does not settle transfer. Gaussian evidence targets a different error shape than absolute-error scoring. This is a plausible supervision mismatch, not a diagnosis proved by the current partial outcomes.',
            prerequisite='Read exact E264/E265 contrasts and the remaining functional fold first. If negative, test actual noise/likelihood or median-supervision change rather than rotation of kernels/bounds/iterations/seeds.',
            boundary='Robust row weights, latent effects, target transforms and representation must use their current fit labels only. Inner selection may choose a declared training setting; outer query labels and official scores never enter refit. Repeated dev remains reused development.',
            validation='Verify objective and gradients, controlled reduction, positive-definite solver, current-fit query/refit isolation, serialization and actual learning/weight traces before any new freeze.',
            resource='Current two2.4GB-reserved GP workers use existing admission. No new job is claimed or forced into the remaining5GB reserve while controls are running.'),
        limitations=dict(LOCAL_ONLY=True,reused_development=True,no_untouched_confirm=True,
            official_scores_used=False,full_paper_Dream_RSI_RRSI=False))
    with dest.open('x',encoding='utf-8') as f:json.dump(review,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8'))
    ledger.extend(v['job_id'] for v in observed if v['job_id'] not in ledger)
    save(ROOT/'reviewed_jobs.json',ledger)
    print(json.dumps(dict(reviewed=len(ledger),contrasts=contrasts,
        shared_prior_correlations=[[s['shared_function_prior_correlation'] for s in v['actual_joint_optimization']] for v in observed])))

if __name__=='__main__':main()
