"""Change actual observation inference, avoiding duplicate Gaussian refits."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def prepare():
    review=json.loads((ROOT/'REVIEW_15B.json').read_text('utf-8'))
    if len(review['observed'])!=3 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8')))<191:
        raise ValueError('Read actual completed contrasts first')
    tests=json.loads((ROOT/'TEST_REPORT.json').read_text('utf-8'))
    if tests.get('laplace_kernel_tests',{}).get('passed')!=7:raise ValueError('Inference contracts missing')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf-8'))
    names=('laplace_kernel.py','centered_gp.py','fit_centered_kernel.py','model_common.py','experiment_worker.py')
    files={name:sha(ROOT/name) for name in names}
    # The new unchanged-Gaussian wrapper is bitwise equal in engineering tests.
    # Prove underlying historical fit code is identical before reusing controls.
    historical=[]
    for fold in ('dev0','dev1','dev2'):
        jobp=ROOT/'jobs'/f'E262_UncenteredRoughControl__{fold}.json'
        job=json.loads(jobp.read_text('utf-8'))
        resultp=ROOT/'results'/jobp.name;result=json.loads(resultp.read_text('utf-8'))
        if result['status']!='completed' or job['config']!={'centered':False,'marginal':'matern32','max_order':3}:
            raise ValueError('Historical Gaussian control mismatch')
        for name in names[1:]:
            if job['source_files'][name]!=files[name]:raise ValueError('Changed historical covariance/worker source')
        historical.append(dict(fold=fold,job_sha256=sha(jobp),result_sha256=sha(resultp),
            source_hash=result['source_hash'],metrics=result['metrics'],same_underlying_fit_source=True,
            wrapper_no_change_mode_bitwise_tested=True,reused_historical_development=True))
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for name in names:
        p=source/name
        if p.exists() and sha(p)!=files[name]:raise ValueError('Frozen source differs')
        if not p.exists():shutil.copyfile(ROOT/name,p)
    arms=[('E266_TimeLaplaceKernelMAP',dict(laplace_targets='time')),
          ('E267_DualLaplaceKernelMAP',dict(laplace_targets='dual'))]
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),jobs=6,new_configurations=2,
        reused_exact_Gaussian_control_folds=3,source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_15B.json'),
        policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
        mechanism='Fit current-subset Gaussian rough interaction covariance/linear mean/noise; freeze them and replace latent Gaussian posterior-mean inference with convex regularized standardized-log LAD. Solve Laplace-observation MAP by actual ADMM primal/dual steps. Laplace scale sqrt(v/2) preserves fitted observation variance; no noise/scale/seed grid.',
        causal_rationale='Active functional coupling losesW073/3 and harmsTime versus exact diagonal control on both observed folds. The useful rough input representation still losesW07. Changing observation inference tests a different supervision component rather than coupling bounds or iteration caps. Gaussian likelihood/WMAPE mismatch is a plausible cause, not a proven one.',
        controls=['Time-only and dual posterior changes use exactly the same frozen current-fit covariance/mean/noise construction.',
            'Time-only must preserve the Gaussian Iron predictions bitwise.',
            'Gaussian no-change wrapper is bitwise tested against centered_gp using raw rough configuration. Underlying source hashes equal all3 completed E262 controls. Reuse these samefold controls instead of spending three duplicate training jobs.',
            'Gaussian hyperparameters are still estimated by current-fit marginal likelihood; this is a two-stage estimator, not full Laplace marginal-evidence optimization.'],
        historical_control_evidence=historical,
        fit_scope='Current official fit rows only. Current-fit GP geometry, means, log target transform and noise are rebuilt for each selection/refit stage. ADMM uses fit residual labels only. Query labels/inputs, parent outputs and official receipts do not fit geometry, noise or latent coefficients.',
        optimizer='Underlying Gaussian45 single-start L-BFGS-B plus fixed200 ADMM maximum with1e-5 primal/dual tolerances. Record actual convergence/budget termination. No post-hoc gain calibration or larger-step/seed sweep.',
        boundary='Regularized LAD in standardized log units is not identical to physical WMAPE. Latent MAP is not a computed full posterior median. ADMM is convex optimization, not reinforcement learning or neural predictive coding; prior PC/Attention opportunities remain separately open.',
        unfinished_controls='Existing final diagonal and correlated-noise jobs continue unchanged; do not claim them negative before results. New loss contrast is independent of declaring their effect.',
        tests_report_sha256=sha(ROOT/'TEST_REPORT.json'),new_implementation_tests=7,
        computation='Single-output factorized n<=1377 kernel MAP; no full joint derivative tensor. Inherited GP peak budget3.0GB perworker plus observed admission preserves5GB and CPU headroom. Existing daemon only.',
        primary_sources=['https://web.stanford.edu/~boyd/papers/admm_distr_stats.html',
            'https://gaussianprocess.org/gpml/chapters/RW9.pdf'],
        attribution='Original controlled Laplace-observation MAP implementation; literature supplies general non-Gaussian GP and proximal splitting principles. No external data or pretrained weights. Not Laplace approximation classification from GPML chapter3.',
        status='tested and frozen; actual predictive gain unknown',LOCAL_ONLY=True,reused_dev=True,official_scores_used=False)
    dest=ROOT/'BATCH_16_PROPOSAL.json'
    if dest.exists():raise ValueError('Duplicate proposal')
    save(dest,proposal)
    for i,(eid,cfg) in enumerate(arms):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=eid+'__'+fold,experiment_id=eid,module='laplace_kernel.py',config=cfg,
                root=str(ROOT),fold=fold,seed=261002,order=1500+i*3+f,source_directory=str(source),
                source_files=files,source_hash=digest,dataset_sha256=sha(ROOT/'data/dataset.npz'),
                protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
                parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
                feedback_sha256=sha(ROOT/'REVIEW_15B.json'),proposal_sha256=sha(dest),
                created_at=datetime.now(timezone.utc).isoformat(),exploration_policy=policy['selected_policy'],
                protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
                claims_scope='LOCAL ONLY; controlled actual observation-loss/inference change; reused dev',
                official_scores_used_for_fit_calibration_or_reward=False)
            p=ROOT/'jobs'/(job['job_id']+'.json')
            if p.exists():raise ValueError('Duplicate job')
            save(p,job)
    print(json.dumps(dict(jobs=6,reused_controls=3,source_hash=digest,status=proposal['status'])))

if __name__=='__main__':prepare()
