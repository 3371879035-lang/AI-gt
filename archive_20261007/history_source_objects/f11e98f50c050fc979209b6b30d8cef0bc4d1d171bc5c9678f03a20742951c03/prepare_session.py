"""Freeze evidence-driven architecture changes into a separate owned queue."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil

ROOT=Path(__file__).resolve().parent
HISTORY=ROOT.parent/'20261002_structural_reset'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() and sha(src)!=sha(dst):raise ValueError('Existing immutable input differs')
    if not dst.exists():shutil.copyfile(src,dst)

def review_history():
    records=[]
    for directory in (HISTORY/'results',HISTORY/'batch2_typed_additive'/'results'):
        for path in sorted(directory.glob('*.json')):
            r=json.loads(path.read_text('utf-8'))
            curve=json.loads(Path(r['curves_path']).read_text('utf-8'))
            records.append(dict(job_id=r['job_id'],experiment_id=r['experiment_id'],fold=r['fold'],
                delta=r['score_delta_vs_same_local_parent'],score=r['metrics']['score'],parent=r['parent_metrics']['score'],
                train_score=r['train_metrics']['score'],selection_score=r['selection_metrics']['score'],
                epochs=r['selected_settings']['epochs'],last_selection_curve=curve['selection'][-1],
                source_hash=r['source_hash'],result_sha256=sha(path)))
    summary=dict(time=datetime.now(timezone.utc).isoformat(),completed_config_fold_runs=len(records),
        records=records,matched_parent='actual W07 fit-local same fold',official_scores_used=False,
        reused_development=True,diagnosis=[
        'All first30 matched folds are behind W07. Do not relaunch the failed attention/typed recipe.',
        'E109/E110 dev1 training scores are also low; generic overfitting does not explain this fold.',
        'Attention PC has mixed same-origin gains; retain PC but change representation and supervised ensemble mechanism.',
        'New trials change shared-weight ensembling and fit-only row retrieval, with controls; efficacy unknown.'])
    save(ROOT/'HISTORY_REVIEW.json',summary)
    return summary

def prepare():
    review=review_history()
    if review['completed_config_fold_runs']!=30:raise ValueError('History completion count changed; review explicitly')
    for name in ('dataset.npz','protocol.json'):copy(HISTORY/'data'/name,ROOT/'data'/name)
    for fold in ('dev0','dev1','dev2'):
        for name in ('predictions.npz','metadata.json'):copy(HISTORY/'data/parents_w07'/fold/name,ROOT/'data/parents_w07'/fold/name)
    copy(HISTORY/'experiment_worker.py',ROOT/'experiment_worker.py')
    names=['experiment_worker.py','model_common.py','ensemble_models.py','retrieval_models.py']
    files={name:sha(ROOT/name) for name in names}
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest();source=ROOT/'snapshots'/digest[:20]
    for name in names:copy(ROOT/name,source/name)
    arms=[
      ('E201_SharedEnsemble','ensemble_models.py',dict(members=16,use_pc=False),'Joint shared-weight ensemble with fit-only piecewise features'),
      ('E202_SingleMLPControl','ensemble_models.py',dict(members=1,use_pc=False),'Same representation and backbone without implicit ensembling'),
      ('E203_SharedEnsembleJointPC','ensemble_models.py',dict(members=16,use_pc=True),'Unrolled target/latent inference trains shared ensemble end-to-end'),
      ('E204_LearnedNeighborhood','retrieval_models.py',dict(fixed_metric=False),'Fit-only nonlinear metric and stochastic nonself label context'),
      ('E205_FixedNeighborhoodControl','retrieval_models.py',dict(fixed_metric=True),'Fixed-feature neighbor predictor as mechanism control'),
      ('E206_RetrievedOOFResidual','retrieval_models.py',dict(fixed_metric=False,target_mode='parent_residual'),'Learn neighbor geometry for full OOF-parent residual correction'),
    ]
    for index,(identity,module,config,hypothesis) in enumerate(arms):
        for n,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;m=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=identity+'__'+fold,experiment_id=identity,module=module,config=config,hypothesis=hypothesis,
                root=str(ROOT),fold=fold,seed=261002,order=index*3+n,source_directory=str(source),source_files=files,source_hash=digest,
                dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
                parent_recipe_hash=m['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
                created_at=datetime.now(timezone.utc).isoformat(),feedback_sha256=sha(ROOT/'HISTORY_REVIEW.json'),
                claims_scope='LOCAL ONLY; reused dev; no performance claim at launch',official_scores_used_for_fit_calibration_or_reward=False)
            path=ROOT/'jobs'/(job['job_id']+'.json')
            if path.exists() and json.loads(path.read_text('utf-8'))!=job:
                if json.loads(path.read_text('utf-8'))['source_hash']!=digest:raise ValueError('Frozen job changed')
            elif not path.exists():save(path,job)
    record=dict(status='frozen',jobs=18,mechanisms_and_controls=6,source_hash=digest,
                feedback_sha256=sha(ROOT/'HISTORY_REVIEW.json'),design_by='Codex reading matched results and primary algorithm papers',
                no_external_data_or_pretrained_weights=True,no_official_reward=True)
    save(ROOT/'BATCH_01_PROPOSAL.json',record);return record

if __name__=='__main__':print(json.dumps(prepare(),ensure_ascii=False))
