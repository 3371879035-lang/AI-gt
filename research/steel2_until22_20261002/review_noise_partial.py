"""Bind two noise controls completed during the source-development check."""
from pathlib import Path
from datetime import datetime,timezone
import json
import numpy as np
from controller import save
from review_interaction_gp_partial import digest
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_15D.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    observed=[];controls=[]
    for fold in ('dev0','dev1'):
        p=ROOT/'results'/f'E265_CorrelatedNoiseControl__{fold}.json';v=json.loads(p.read_text('utf-8'))
        if v['status']!='completed':raise ValueError('Incomplete noise result')
        cp=Path(v['curves_path']);curves=json.loads(cp.read_text('utf-8'));stages=[]
        for stage in ('selection','refit'):
            for row in curves[stage]:
                t=row['joint_optimizer_trace'];loss=[z['log_marginal_loss'] for z in t if 'log_marginal_loss' in z]
                N=np.asarray(row['learned_observation_covariance'])
                stages.append(dict(stage=stage,first_objective=loss[0],last_objective=loss[-1],
                    last_five_objectives=loss[-5:],optimizer_status=t[-1],
                    B=row['learned_shared_output_covariance'],noise=N.tolist(),
                    learned_fit_observation_correlation=float(N[0,1]/np.sqrt(N[0,0]*N[1,1])),
                    joint_parameter_vector=row['joint_parameter_vector'],query_noise_covariance=False))
        observed.append(dict(job_id=v['job_id'],source_hash=v['source_hash'],result_sha256=digest(p),curves_sha256=digest(cp),
            delta=v['score_delta_vs_same_local_parent'],metrics=v['metrics'],parent_metrics=v['parent_metrics'],
            train_metrics=v['train_metrics'],selection_metrics=v['selection_metrics'],
            dataset_sha256=v['dataset_sha256'],protocol_sha256=v['protocol_sha256'],parent_recipe_hash=v['parent_recipe_hash'],
            actual_joint_optimization=stages,same_checkpoint_steps=v['same_checkpoint_steps']))
        bp=ROOT/'results'/f'E264_DiagonalLatentControl__{fold}.json';b=json.loads(bp.read_text('utf-8'))
        for key in ('dataset_sha256','protocol_sha256','parent_recipe_hash','source_hash','seed'):
            if v[key]!=b[key]:raise ValueError('Unmatched exact noise control')
        controls.append(dict(fold=fold,noise_minus_diagonal=v['metrics']['score']-b['metrics']['score'],
            iron_contribution=50*(b['metrics']['wmape_iron']-v['metrics']['wmape_iron']),
            time_contribution=50*(b['metrics']['wmape_time']-v['metrics']['wmape_time']),
            input_hashes=[digest(p),digest(bp)]))
    review=dict(time=datetime.now(timezone.utc).isoformat(),batch=15,
        status='PARTIAL: eight of nine read; last correlated-noise fold running at inspection',
        earlier_review_sha256=digest(ROOT/'REVIEW_15C.json'),observed=observed,exact_mechanism_controls=controls,
        findings=[
            'Both noise controls lose matchedW07(-.139203/-.111089), with both targets worse thanW07. Neither is a reliable new candidate.',
            'Relative to exact diagonal control, overall is mixed(-.006793/+.016732). Iron improves both available folds while Time worsens both. Preserve that target-specific evidence without promoting a parent-losing predictor or pronouncing the unknown third fold.',
            'All four fit-stage likelihood optimizers hit45. Estimated same-row observation correlation is about .377-.417, active rather than inert; this is a fitted covariance property and not proof of a physical or generator noise mechanism.',
            'Current independently queued Laplace observation-MAP tests use unchanged independent geometry and are distinct from this paired-noise hypothesis. Existing noise job runs to completion; no foreign process or running snapshot is modified.'
        ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,no_untouched_confirm=True))
    with dest.open('x',encoding='utf-8') as f:json.dump(review,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8'))
    ledger.extend(v['job_id'] for v in observed if v['job_id'] not in ledger);save(ROOT/'reviewed_jobs.json',ledger)
    print(json.dumps(dict(reviewed=len(ledger),controls=controls)))

if __name__=='__main__':main()
