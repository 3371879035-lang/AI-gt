"""Change relational credit assignment and target origin after masked results."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,os
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(tmp,p)
def prepare():
    review=json.loads((ROOT/'REVIEW_06.json').read_text('utf-8'))
    if len(review['observed'])!=12:raise ValueError('Review actual masked outcomes first')
    names=['experiment_worker.py','model_common.py','pair_context.py','pair_training.py']
    files={n:sha(ROOT/n) for n in names};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n in names:
        target=source/n
        if target.exists() and sha(target)!=files[n]:raise ValueError('Frozen source changed')
        if not target.exists():shutil.copyfile(ROOT/n,target)
    arms=[('E225_DirectPairSupervisedAttention',dict(target_mode='direct',pair_supervision=True,joint_pc=False)),
          ('E226_DirectPairAttentionJointPC',dict(target_mode='direct',pair_supervision=True,joint_pc=True)),
          ('E227_DirectContextMeanLossControl',dict(target_mode='direct',pair_supervision=False,joint_pc=False)),
          ('E228_ResidualPairSupervisedAttention',dict(target_mode='parent_residual',pair_supervision=True,joint_pc=False))]
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf-8'))
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),jobs=12,configurations_and_controls=4,source_hash=digest,
      feedback_sha256=sha(ROOT/'REVIEW_06.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),
      mechanism='Supervise individual nonself relation estimates as well as their pooled prediction; reconstruct absolute targets from labeled fit contexts instead of only OOF-parent residuals.',
      paired_controls=['E225 vs E227 isolates per-relation supervised credit assignment','E226 vs E225 isolates joint target/latent PC','E225 vs E228 asks whether absolute target relationships carry more learnable structure than the parent residual origin'],
      interpretation='Frozen random geometry uses the observed regularization effect; no more field reconstruction epochs or failed seed/lr rotation. Different target normalization prevents treating absolute-vs-residual loss scales as directly identical.',
      supervision='Only current fit labels, with own context labels masked. Internal selection picks supervised epochs; refit receives fixed settings and never query targets.',
      status='tested and frozen; accuracy unknown',engineering_tests=6,official_scores_used=False,reused_dev=True,
      complete_paper_system=False,arbitrary_model_self_code=False)
    save(ROOT/'BATCH_07_PROPOSAL.json',proposal)
    for a,(identity,config) in enumerate(arms):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;m=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=identity+'__'+fold,experiment_id=identity,module='pair_context.py',config=config,root=str(ROOT),fold=fold,seed=261002,
              hypothesis=proposal['mechanism'],order=600+a*3+f,source_directory=str(source),source_files=files,source_hash=digest,
              dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=m['parent_recipe_hash'],
              parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
              feedback_sha256=sha(ROOT/'REVIEW_06.json'),proposal_sha256=sha(ROOT/'BATCH_07_PROPOSAL.json'),created_at=datetime.now(timezone.utc).isoformat(),
              exploration_policy=policy['selected_policy'],protected_new_supervision_and_origin=True,
              claims_scope='LOCAL ONLY; repeated dev; nonself fit label context; absolute or legal OOF-residual target origin',official_scores_used_for_fit_calibration_or_reward=False)
            p=ROOT/'jobs'/(job['job_id']+'.json')
            if p.exists():raise ValueError('Duplicate queue insertion')
            save(p,job)
    print(json.dumps({k:proposal[k] for k in ('jobs','source_hash','feedback_sha256','status')}))
if __name__=='__main__':prepare()
