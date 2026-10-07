"""Queue a new learning representation after Codex reviewed batch1 failures."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil

ROOT=Path(__file__).resolve().parent
FOLLOW=ROOT/'batch2_typed_additive'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
def copy(src,dst):
    dst.parent.mkdir(parents=True,exist_ok=True)
    if dst.exists() and sha(src)!=sha(dst):raise ValueError('Existing batch copy differs')
    if not dst.exists():shutil.copyfile(src,dst)

def prepare():
    review=json.loads((ROOT/'FIRST_FEEDBACK_REVIEW.json').read_text('utf-8'))
    if review['completed_first_batch_folds']!=24:raise ValueError('Feedback not a completed first batch')
    for name in ('dataset.npz','protocol.json'):copy(ROOT/'data'/name,FOLLOW/'data'/name)
    for fold in ('dev0','dev1','dev2'):
        for name in ('predictions.npz','metadata.json'):copy(ROOT/'data/parents_w07'/fold/name,FOLLOW/'data/parents_w07'/fold/name)
    copy(ROOT/'batch_controller.py',FOLLOW/'batch_controller.py')
    names=['experiment_worker.py','typed_additive_pc.py']
    files={n:sha(ROOT/n) for n in names};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=FOLLOW/'snapshots'/digest[:20]
    for n in names:copy(ROOT/n,source/n)
    arms=[('E109_TypedAdditiveJointPC',True),('E110_TypedAdditiveDirectControl',False)]
    for index,(identity,pc) in enumerate(arms):
        for n,fold in enumerate(('dev0','dev1','dev2')):
            parent=FOLLOW/'data/parents_w07'/fold;m=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=identity+'__'+fold,experiment_id=identity,module='typed_additive_pc.py',config=dict(use_pc=pc,max_epochs=200),
                hypothesis='Train fieldwise main effects and sparse cross-field interactions from scratch with nominal spout; '+('joint target/latent PC' if pc else 'noPC mechanism control'),
                root=str(FOLLOW),fold=fold,seed=261002,order=index*3+n,source_directory=str(source),source_files=files,source_hash=digest,
                dataset_sha256=sha(FOLLOW/'data/dataset.npz'),protocol_sha256=sha(FOLLOW/'data/protocol.json'),
                parent_recipe_hash=m['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
                created_at=datetime.now(timezone.utc).isoformat(),feedback_sha256=sha(ROOT/'FIRST_FEEDBACK_REVIEW.json'),
                claims_scope='LOCAL ONLY; reused dev; hypothesis, not gain',official_scores_used_for_fit_calibration_or_reward=False)
            path=FOLLOW/'jobs'/(job['job_id']+'.json')
            if path.exists() and json.loads(path.read_text('utf-8'))['source_hash']!=digest:raise ValueError('Immutable job differs')
            if not path.exists():save(path,job)
    record=dict(status='frozen',jobs=6,mechanisms=2,feedback_sha256=sha(ROOT/'FIRST_FEEDBACK_REVIEW.json'),source_hash=digest,
        source_design_by='Codex after actual curves/paired comparisons',official_score_reward=False,not_parameter_or_seed_rotation=True)
    save(FOLLOW/'PROPOSAL.json',record);return record

if __name__=='__main__':print(json.dumps(prepare(),ensure_ascii=False))
