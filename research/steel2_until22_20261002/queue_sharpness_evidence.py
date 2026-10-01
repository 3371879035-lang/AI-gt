"""Two feedback-driven mechanisms, independent origins and matched controls."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,os
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(tmp,p)
def freeze(module):
    names={'field_sharpness.py':['field_sharpness.py','model_common.py','sharpness.py'],
           'warm_sharpness.py':['warm_sharpness.py','sharpness.py'],
           'sparse_evidence.py':['sparse_evidence.py','model_common.py']}[module]
    sources={name:ROOT/name for name in names}
    sources['experiment_worker.py']=ROOT/('warm_worker_template.py' if module=='warm_sharpness.py' else 'experiment_worker.py')
    files={name:sha(p) for name,p in sources.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    directory=ROOT/'snapshots'/digest[:20];directory.mkdir(parents=True,exist_ok=True)
    for name,p in sources.items():
        target=directory/name
        if target.exists() and sha(target)!=files[name]:raise ValueError('Frozen source changed')
        if not target.exists():shutil.copyfile(p,target)
    return directory,files,digest
def prepare():
    review=json.loads((ROOT/'REVIEW_08.json').read_text('utf-8'))
    if len(review['observed'])!=12:raise ValueError('Review actual histogram outcomes first')
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf-8'))
    arms=[
      ('E233_DirectFieldAttentionSAM','field_sharpness.py',dict(optimizer='sam',target_mode='direct',objective='point')),
      ('E234_DirectFieldAttentionAdamControl','field_sharpness.py',dict(optimizer='adam',target_mode='direct',objective='point')),
      ('E235_WarmExpertSharpness','warm_sharpness.py',dict(objective='pooled',max_epochs=80,learning_rate=.0003,sharp_radius=.05)),
      ('E236_DirectSparseEvidenceInteractions','sparse_evidence.py',dict(target_mode='direct',interactions=True)),
      ('E237_DirectSparseEvidenceAdditiveControl','sparse_evidence.py',dict(target_mode='direct',interactions=False)),
      ('E238_ResidualSparseEvidenceInteractions','sparse_evidence.py',dict(target_mode='parent_residual',interactions=True)),
    ]
    snapshots={module:freeze(module) for _,module,_ in arms}
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),jobs=18,configurations_and_controls=6,
        feedback_sha256=sha(ROOT/'REVIEW_08.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),
        sources={k:v[2] for k,v in snapshots.items()},
        mechanisms=['Two-pass parameter-neighborhood minimax objective on direct field Attention and fit-local warm expert refinement; restore base weights before the optimizer update and retain epoch0 for warm selection.',
                    'Fit-only empirical-Bayes posterior relevance for explicit global numeric interactions and nominal-spout gates; independent absolute-target origin and legal OOF-residual version.'],
        rationale='DirectCDF has a large fit/query gap; residualCDF best epochs are very early and later fitting hurts inner validation. Flat-neighborhood learning tests a different objective, not more failed epochs. Fit-only residual feature correlations are small; sparse relevance is a competing signal-vs-noise hypothesis, not a presumed gain.',
        paired_controls=['E233 vs E234: same field Attention point model and batch/epoch budget, SAM vs Adam.',
                         'E235 vs historical E217: same warm manifests/folds/seed, pooled objective, max80 and lr.0003; parameter-neighborhood objective changes.',
                         'E236 vs E237: posterior relevance with vs without global cross-field interactions.',
                         'E236 vs E238: absolute-target vs fit-local OOF-residual origin, both Gaussian empirical-Bayes estimators.'],
        historical_negative='Previous polynomial/LAD/rational recipes were negative; posterior relevance and Gaussian estimation change the learning mechanism but do not make polynomial feature space untouched.',
        primary_sources=['https://research.google/pubs/sharpness-aware-minimization-for-efficiently-improving-generalization/',
                         'https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.ARDRegression.html'],
        architecture_only=True,no_external_data_or_weights=True,engineering_tests=10,
        supervision='Fit-only loss/evidence/preprocessing/weights. Only inner selection selects neural epochs. ARD evidence uses no inner/query labels. Fixed refit is reconstructed from its fit partition.',
        status='tested and frozen; accuracy unknown',official_scores_used=False,reused_dev=True,
        complete_paper_dream_system=False,arbitrary_model_self_code=False)
    save(ROOT/'BATCH_09_PROPOSAL.json',proposal)
    for a,(identity,module,config) in enumerate(arms):
        source,files,digest=snapshots[module]
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=identity+'__'+fold,experiment_id=identity,module=module,config=config,root=str(ROOT),fold=fold,seed=261002,
                order=800+a*3+f,source_directory=str(source),source_files=files,source_hash=digest,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
                parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),
                parent_metadata_sha256=sha(parent/'metadata.json'),feedback_sha256=sha(ROOT/'REVIEW_08.json'),
                proposal_sha256=sha(ROOT/'BATCH_09_PROPOSAL.json'),created_at=datetime.now(timezone.utc).isoformat(),
                exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,
                hypothesis=proposal['mechanisms'][1 if module=='sparse_evidence.py' else 0],
                claims_scope='LOCAL ONLY; reused development; same W07 recipe; fit-only evidence or minimax objective',
                official_scores_used_for_fit_calibration_or_reward=False)
            if module=='warm_sharpness.py':
                job.update(requires_warm_experts=True,warm_manifest_sha256=sha(ROOT/'data/warm_experts'/fold/'manifest.json'),
                           warm_scope='actual13 of19 W07 pool, per-stage fit-bound weights, not full deployment or seven-network T2')
            path=ROOT/'jobs'/(job['job_id']+'.json')
            if path.exists():raise ValueError('Duplicate queue insertion')
            save(path,job)
    print(json.dumps(dict(jobs=18,sources=proposal['sources'],status=proposal['status'])))
if __name__=='__main__':prepare()
