"""Freeze structural field factorization plus prior positive SAM confirmation."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil
from controller import save
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def prepare():
    review=json.loads((ROOT/'REVIEW_11.json').read_text('utf-8'))
    if len(review['observed'])!=18:raise ValueError('Read actual paired learning results first')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf-8'))
    origins={name:ROOT/name for name in ('tensor_anova.py','model_common.py','warm_sharpness.py','sharpness.py')}
    origins['experiment_worker.py']=ROOT/'warm_worker_template.py'
    files={name:sha(p) for name,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for name,p in origins.items():
        target=source/name
        if target.exists() and sha(target)!=files[name]:raise ValueError('Immutable source changed')
        if not target.exists():shutil.copyfile(p,target)
    arms=[
     ('E250_TargetSchemaTensorInteractions','tensor_anova.py',dict(interaction_order=3,target_schema='time_recipe'),261002),
     ('E251_TargetSchemaAdditiveControl','tensor_anova.py',dict(interaction_order=1,target_schema='time_recipe'),261002),
     ('E252_AllFieldTensorControl','tensor_anova.py',dict(interaction_order=3,target_schema='all_fields'),261002),
     ('E253_TargetSchemaTensorResidual','tensor_anova.py',dict(interaction_order=3,target_schema='time_recipe',target_mode='parent_residual'),261002),
     ('E254_WarmSAMTrainingOrderConfirm','warm_sharpness.py',dict(objective='pooled',max_epochs=80,learning_rate=.0003,sharp_radius=.05),261103)]
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),jobs=15,configurations_and_controls=5,source_hash=digest,
     feedback_sha256=sha(ROOT/'REVIEW_11.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),
     mechanism='Learn smooth univariate target-specific field effects plus rank8 factorized pair/triple interactions over distinct fields. Preserve low-order structure rather than unrestricted dense field mixing or agreement energy. Separately confirm the genuinely positive warm SAM mechanism with new minibatch order.',
     causal_rationale='Fit-label energy separation improved relative controls on2/3 direct folds, but all12 direct models generalize well below W07; frozen expert hidden residual corrections select near epoch0. Warm parent uses selected per-field nonlinear bodies and explicit low-order interactions. Test whether shared separable nonlinear factors improve that structural bias, instead of retuning failed PC phases.',
     controls=['E250/E251 share fit quantile field basis, additive hidden width, masks, loss, seed and epoch budget; only learned pair/triple CP factor terms are included or omitted.',
       'E250/E252 differ only a declared historical canonical ten-field Time mask vs all22 fields. Iron uses all fields in both; nominal spout is one whole category packet.',
       'E253 uses the same factor architecture on legal fit-OOF W07 residuals; this is a modeling-origin contrast, not a fair isolated representation comparison.',
       'E254 exactly matches prior positive E235 warm SAM recipe, fit-bound13-member manifests, budget and radius, while changing minibatch order. Reused dev folds are not independent worlds. No negative-recipe seed sweep.'],
     representation='Fit-only quantile ramps, GELU univariate main functions and tanh univariate factor functions. Factor products exclude repeated fields via elementary symmetric sums, not raw polynomial degree expansion. Function anchors recomputed from current fit partition; categorical field never assigned an ordinal distance.',
     limitations=['No claim of feature-mask causality or physical law. The historical Time feature list is a frozen architectural prior, not selected from query labels.',
       'Anchored functions remove constant reference effects; they are not orthogonal functional ANOVA under correlated features.',
       'Rank/order/budget fixed before new runs; architecture-only synthesis of NAM and HOFM ideas, not exact paper implementation.',
       'Seven engineering tests cannot establish generalization or official acceptance. No external data/weights.',
       'Attention/PC remains a research opportunity but the failed free/clamped energy recipes are paused; new representation effectiveness unknown.'],
     primary_sources=['https://arxiv.org/abs/2004.13912','https://papers.nips.cc/paper_files/paper/2016/hash/158fc2ddd52ec2cf54d3c161f2dd6517-Abstract.html'],
     new_implementation_tests=7,status='tested and frozen; effectiveness unknown',LOCAL_ONLY=True,reused_dev=True,
     official_scores_used=False,complete_paper_Dream_RSI_RRSI=False,arbitrary_model_self_code=False)
    save(ROOT/'BATCH_12_PROPOSAL.json',proposal)
    for i,(eid,module,cfg,seed) in enumerate(arms):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=eid+'__'+fold,experiment_id=eid,module=module,config=cfg,root=str(ROOT),fold=fold,seed=seed,
             order=1100+i*3+f,source_directory=str(source),source_files=files,source_hash=digest,
             dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=meta['parent_recipe_hash'],
             parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
             feedback_sha256=sha(ROOT/'REVIEW_11.json'),proposal_sha256=sha(ROOT/'BATCH_12_PROPOSAL.json'),created_at=datetime.now(timezone.utc).isoformat(),
             exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=module=='tensor_anova.py',hypothesis=proposal['mechanism'],
             claims_scope='LOCAL ONLY; reused development; same W07 parent; structural factorization or positive-mechanism confirmation',official_scores_used_for_fit_calibration_or_reward=False)
            if module=='warm_sharpness.py':job.update(requires_warm_experts=True,warm_manifest_sha256=sha(ROOT/'data/warm_experts'/fold/'manifest.json'),
                warm_scope='actual13 of19 current fit-bound W07 pool, not full-data deployment',confirmation_of='E235_WarmExpertSharpness__'+fold)
            path=ROOT/'jobs'/(job['job_id']+'.json')
            if path.exists():raise ValueError('Duplicate insertion')
            save(path,job)
    print(json.dumps(dict(jobs=15,source_hash=digest,status=proposal['status'])))
if __name__=='__main__':prepare()
