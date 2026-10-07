"""Freeze a changed covariance structure after factor/control diagnosis."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare():
    review=json.loads((ROOT/'REVIEW_12.json').read_text('utf-8'))
    if len(review['observed'])!=15:raise ValueError('Review all actual structural and confirmation outcomes first')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf-8'))
    origins={name:ROOT/name for name in ('interaction_gp.py','interaction_kernel.py','model_common.py','experiment_worker.py')}
    files={name:sha(p) for name,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for name,p in origins.items():
        target=source/name
        if target.exists() and sha(target)!=files[name]:raise ValueError('Immutable source changed')
        if not target.exists():shutil.copyfile(p,target)
    arms=[
      ('E255_TargetSchemaInteractionGP',dict(max_order=3,target_schema='time_recipe')),
      ('E256_TargetSchemaAdditiveGPControl',dict(max_order=1,target_schema='time_recipe')),
      ('E257_AllFieldInteractionGPControl',dict(max_order=3,target_schema='all_fields')),
      ('E258_LogTargetInteractionGP',dict(max_order=3,target_schema='time_recipe',target_link='log'))]
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),jobs=12,configurations_and_controls=4,source_hash=digest,
      feedback_sha256=sha(ROOT/'REVIEW_12.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),
      mechanism='Replace finite learned neural tensor factors with a Gaussian-process prior over sums of smooth one/two/three-field interactions. Fit-only marginal likelihood jointly learns each field scale, each interaction-order variance and observation noise. Compare additive covariance, all-field covariance and a monotone log-target generative link.',
      causal_rationale='Tensor interactions beat additive-only by1.35-1.69 local points and the canonical Time schema beats unrestricted fields across3 folds, but neural factors still overfit and lose W07. Preserve this evidenced low-dimensional structure while changing function estimation, uncertainty and target link, not just tensor rank or seed. Warm SAM confirmation is mixed and should not be promoted by selecting its original seed.',
      controls=['E255/E256 differ only the presence of pair/triple covariance terms with independently learned order variances. Each smooth univariate covariance and linear mean is otherwise the same.',
        'E255/E257 differ the declared historical Time schema; Iron remains all numeric fields plus one nominal spout field. All categories use equality, not ordinal distance.',
        'E258 uses the same covariance and fields but models log-positive targets; monotone exp(mean log latent) is a conditional median under the assumed Gaussian latent model, not an empirical guarantee of WMAPE optimality.',
        'Earlier E213/E214 used full-vector ARD Matern covariance, not low-order sums of distinct-coordinate kernels; those negatives remain valid and are not rerun.'],
      estimator='Constant center and ridge linear mean fitted on the current fit rows, then GP residual posterior with learned WhiteKernel observation noise. Exact Gaussian marginal likelihood optimizes only fit labels. No query labels in kernel, mean, transform, refit, noise estimation or step selection; each outer refit rebuilds all parameters and statistics.',
      computation='Single-start L-BFGS-B capped45 iterations, no restart/length-scale grid, callback for own session stop. Record objective trace and optimizer success/termination without claiming global convergence. At least5GB free reserve and conservative2.8GB per-worker peak admission.',
      categorical_definition='spout represented by a single nominal equality kernel; ridge mean uses fit-bound one-hot categories. Arbitrary category renaming leaves kernel unchanged.',
      new_implementation_tests=7,pre_freeze_issue='sklearn converts one-element hyperparameters to scalars; additive-control test caught this before queueing. Normalized scalar/vector handling fixed and all7 tests pass. This is not a failed scientific run.',
      primary_sources=['https://arxiv.org/abs/1112.4394','https://papers.neurips.cc/paper/4221-additive-gaussian-processes'],
      limitations=['Architecture-only original implementation, not the complete paper or full Bayesian structure search.',
        'Repeated development folds are not independent worlds; no untouched final confirmation.',
        'No new Attention/PC batch is forced onto a previously failed energy objective. Those research directions remain available.',
        'Effectiveness unknown; engineering gates and lower uncertainty do not prove official gains.'],
      status='tested and frozen; effectiveness unknown',LOCAL_ONLY=True,reused_dev=True,official_scores_used=False,
      complete_paper_Dream_RSI_RRSI=False,arbitrary_model_self_code=False)
    save(ROOT/'BATCH_13_PROPOSAL.json',proposal)
    for i,(eid,cfg) in enumerate(arms):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=eid+'__'+fold,experiment_id=eid,module='interaction_gp.py',config=cfg,root=str(ROOT),fold=fold,seed=261002,
              order=1200+i*3+f,source_directory=str(source),source_files=files,source_hash=digest,dataset_sha256=sha(ROOT/'data/dataset.npz'),
              protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),
              parent_metadata_sha256=sha(parent/'metadata.json'),feedback_sha256=sha(ROOT/'REVIEW_12.json'),proposal_sha256=sha(ROOT/'BATCH_13_PROPOSAL.json'),
              created_at=datetime.now(timezone.utc).isoformat(),exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,
              hypothesis=proposal['mechanism'],claims_scope='LOCAL ONLY; reused dev; same W07 parent; different smooth interaction covariance and fit-noise estimator',
              official_scores_used_for_fit_calibration_or_reward=False)
            path=ROOT/'jobs'/(job['job_id']+'.json')
            if path.exists():raise ValueError('Duplicate insertion')
            save(path,job)
    print(json.dumps(dict(jobs=12,source_hash=digest,status=proposal['status'])))
if __name__=='__main__':prepare()
