"""Freeze fit-centered/rougher covariance mechanisms after actual GP controls."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def prepare():
    review=json.loads((ROOT/'REVIEW_13B.json').read_text('utf-8'))
    if len(review['observed'])!=6 or len(json.loads((ROOT/'reviewed_jobs.json').read_text('utf-8')))<174:
        raise ValueError('Review remaining actual controls first')
    tests=json.loads((ROOT/'TEST_REPORT.json').read_text('utf-8'))
    if tests.get('fit_centered_gp_tests',{}).get('passed')!=7:raise ValueError('Required pre-freeze contracts missing')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf-8'))
    origins={name:ROOT/name for name in ('centered_gp.py','fit_centered_kernel.py','model_common.py','experiment_worker.py')}
    files={name:sha(p) for name,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for name,p in origins.items():
        dest=source/name
        if dest.exists() and sha(dest)!=files[name]:raise ValueError('Immutable source mismatch')
        if not dest.exists():shutil.copyfile(p,dest)
    arms=[
        ('E259_FitCenteredRBFInteractions',dict(centered=True,marginal='rbf',max_order=3)),
        ('E260_FitCenteredAdditiveControl',dict(centered=True,marginal='rbf',max_order=1)),
        ('E261_FitCenteredRoughInteractions',dict(centered=True,marginal='matern32',max_order=3)),
        ('E262_UncenteredRoughControl',dict(centered=False,marginal='matern32',max_order=3))]
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),jobs=12,configurations_and_controls=4,source_hash=digest,
        feedback_sha256=sha(ROOT/'REVIEW_13B.json'),earlier_feedback_sha256=sha(ROOT/'REVIEW_13A.json'),
        policy_sha256=sha(ROOT/'POLICY_STATE.json'),selected_policy=policy['selected_policy'],
        mechanism='Center each smooth field kernel feature map on current fit reference, normalize by its current fit average centered diagonal, then compose distinct-field products. Independently replace infinitely-smooth RBF numerical-field priors by once-differentiable Matern3/2 functions. Nominal spout equality remains unchanged.',
        causal_rationale='Original interaction covariance beats additive-only1.59-1.80 points but loses W07. Log link improves identity-link on all3 reused folds; Time mask also beats all-field on3/3. Raw field kernels have nonzero means, so their products mix lower-order effects. Centering changes this decomposition and variance normalization avoids silently collapsing higher-order amplitude at long scales. Rough marginal priors separately probe smoothness bias without changing seed/iteration budget.',
        controls=[
            'E259/E260 isolate pair/triple terms within the same centered-normalized RBF family.',
            'E259/E261 isolate numeric marginal smoothness while preserving centering, targets, fields, nominal equality and mean estimator.',
            'E261/E262 contrast centering plus its fit-variance normalization for the same rough marginal functions. It does not isolate centering alone from normalization.',
            'E259 compares with completed E258 log-RBF uncentered history on the same folds/seed/parent. This is reused development evidence, not unseen confirmation.',
            'Earlier full-vector ARD Matern and additive GP negatives remain evidence. These distinct-field products are a new covariance composition, not a claim that Matern was never tried.'
        ],
        boundary='Fit reference contains current training inputs only. Reference means, normalized variance and every corresponding hyperparameter derivative are rebuilt during fit marginal-likelihood optimization. No query population, query label, official score or deployment teacher defines these quantities. Fixed refit reconstructs reference, transform, mean and posterior.',
        optimizer='Same single-start capped45 L-BFGS-B; record convergence status. No restart/scale/iteration grid. Log-positive targets and canonical Time schema are now fixed from observed local controls, hence not independent discoveries.',
        new_implementation_tests=7,tests_report_sha256=sha(ROOT/'TEST_REPORT.json'),
        primary_sources=['https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.KernelCenterer.html',
            'https://scikit-learn.org/stable/modules/generated/sklearn.gaussian_process.kernels.Matern.html',
            'https://arxiv.org/abs/1112.4394'],
        computation='Current fit n<=1377; conservative3.0GB peak perworker, dynamic memory admission leaves5GB and CPU headroom. No foreign process actions.',
        limitations=['Centering each marginal does not imply orthogonal effects under the empirical correlated joint input distribution.',
            'Normalization is part of the changed mechanism and its derivative is included; it is not a post-hoc prediction rescale.',
            'Engineering gates do not imply accuracy; unseen effectiveness remains unknown until actual results.',
            'Repeated development partitions are not independent worlds; no untouched final confirmation.',
            'Codex designs source from feedback. Finite policy replay and execution are not full paper Dream-RSI/RRSI or arbitrary model self-coding.'],
        status='tested and frozen; effectiveness unknown',LOCAL_ONLY=True,reused_dev=True,official_scores_used=False)
    dest=ROOT/'BATCH_14_PROPOSAL.json'
    if dest.exists():raise ValueError('Duplicate proposal')
    save(dest,proposal)
    for i,(eid,config) in enumerate(arms):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=eid+'__'+fold,experiment_id=eid,module='centered_gp.py',config=config,root=str(ROOT),fold=fold,seed=261002,
                order=1300+i*3+f,source_directory=str(source),source_files=files,source_hash=digest,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
                parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),
                parent_metadata_sha256=sha(parent/'metadata.json'),feedback_sha256=sha(ROOT/'REVIEW_13B.json'),
                proposal_sha256=sha(dest),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,
                hypothesis=proposal['mechanism'],claims_scope='LOCAL ONLY; fit-reference centering and rough function-prior controls; reused dev',
                official_scores_used_for_fit_calibration_or_reward=False)
            path=ROOT/'jobs'/(job['job_id']+'.json')
            if path.exists():raise ValueError('Duplicate job')
            save(path,job)
    print(json.dumps(dict(jobs=12,source_hash=digest,status=proposal['status'])))

if __name__=='__main__':prepare()
