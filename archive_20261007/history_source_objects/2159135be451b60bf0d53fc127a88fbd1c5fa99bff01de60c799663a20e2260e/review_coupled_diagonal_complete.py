"""Bind the third diagonal control that finished during source implementation."""
from pathlib import Path
from datetime import datetime,timezone
import json
from controller import save
from review_interaction_gp_partial import digest
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_15C.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    p=ROOT/'results/E264_DiagonalLatentControl__dev2.json';v=json.loads(p.read_text('utf-8'))
    if v['status']!='completed':raise ValueError('Incomplete actual control')
    cp=Path(v['curves_path']);c=json.loads(cp.read_text('utf-8'));traces=[]
    for stage in ('selection','refit'):
        for row in c[stage]:
            t=row['joint_optimizer_trace'];loss=[z['log_marginal_loss'] for z in t if 'log_marginal_loss' in z]
            traces.append(dict(stage=stage,first_objective=loss[0],last_objective=loss[-1],
                last_five_objectives=loss[-5:],optimizer_status=t[-1],
                B=row['learned_shared_output_covariance'],noise=row['learned_observation_covariance'],
                joint_parameter_vector=row['joint_parameter_vector']))
    contrasts=[]
    for fold in ('dev0','dev1','dev2'):
        paths=[ROOT/'results'/f'{eid}__{fold}.json' for eid in ('E263_JointLatentPrivateGP','E264_DiagonalLatentControl')]
        a,b=[json.loads(p.read_text('utf-8')) for p in paths]
        for k in ('dataset_sha256','protocol_sha256','parent_recipe_hash','source_hash','seed'):
            if a[k]!=b[k]:raise ValueError('Unmatched controls')
        contrasts.append(dict(fold=fold,functional_minus_diagonal=a['metrics']['score']-b['metrics']['score'],
            iron_contribution=50*(b['metrics']['wmape_iron']-a['metrics']['wmape_iron']),
            time_contribution=50*(b['metrics']['wmape_time']-a['metrics']['wmape_time']),
            input_hashes=[digest(p) for p in paths]))
    review=dict(time=datetime.now(timezone.utc).isoformat(),batch=15,
        status='PARTIAL: six of nine read; functional and diagonal families complete, correlated-noise controls still separately pending at this inspection',
        earlier_review_sha256=digest(ROOT/'REVIEW_15B.json'),
        observed=[dict(job_id=v['job_id'],source_hash=v['source_hash'],result_sha256=digest(p),curves_sha256=digest(cp),
            delta=v['score_delta_vs_same_local_parent'],metrics=v['metrics'],parent_metrics=v['parent_metrics'],
            train_metrics=v['train_metrics'],selection_metrics=v['selection_metrics'],
            dataset_sha256=v['dataset_sha256'],protocol_sha256=v['protocol_sha256'],parent_recipe_hash=v['parent_recipe_hash'],
            actual_joint_optimization=traces,same_checkpoint_steps=v['same_checkpoint_steps'])],
        exact_mechanism_controls=contrasts,
        findings=[
            'The third diagonal control also losesW07(-.126902) with train96.6431/query96.1872 and both45-iteration stage fits capped. Its Time shared diagonal variance is4.0; do not sweep that bound.',
            'Functional mixing now loses its exact diagonal control3/3(-.010592/-.038250/-.034746), with Time worse3/3. Iron is mixed1/3positive and2/3negative. Retire the unchanged functional coupling recipe without demanding extra seeds.',
            'Correlated-noise outcomes are not inferred from this result and continue unchanged. The independently queued loss/inference experiment is not a claim those pending controls failed.',
            'Batch16 changes inference to actual regularized-log-LAD MAP with seven contracts passed. Its Gaussian covariance-control source is identical to completed samefoldE262 and bitwise tested in no-change mode; no three duplicate Gaussian fitting jobs are needed.'
        ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,no_untouched_confirm=True))
    with dest.open('x',encoding='utf-8') as f:json.dump(review,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n')
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8'))
    if v['job_id'] not in ledger:ledger.append(v['job_id'])
    save(ROOT/'reviewed_jobs.json',ledger)
    print(json.dumps(dict(reviewed=len(ledger),controls=contrasts)))

if __name__=='__main__':main()
