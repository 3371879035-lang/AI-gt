"""Freeze new fit-only representation supervision after actual context failures."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,os
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(tmp,p)
def prepare():
    review=json.loads((ROOT/'REVIEW_05.json').read_text('utf-8'))
    if len(review['observed'])!=9 or not review['all_contextual_trials_below_matched_parent']:
        raise ValueError('Review actual relation-context evidence first')
    mapping={'experiment_worker.py':ROOT/'denoising_worker_template.py'}
    for name in ('model_common.py','context_attention.py','context_training.py','denoising_training.py','masked_context.py'):
        mapping[name]=ROOT/name
    files={name:sha(p) for name,p in mapping.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for name,p in mapping.items():
        destination=source/name
        if destination.exists() and sha(destination)!=files[name]:raise ValueError('Frozen source changed')
        if not destination.exists():shutil.copyfile(p,destination)
    arms=[('E221_MaskedFrozenContextAttention',dict(pretrain=True,freeze_encoder=True,joint_pc=False)),
          ('E222_MaskedAdaptedContextAttentionJointPC',dict(pretrain=True,freeze_encoder=False,joint_pc=True)),
          ('E223_RandomFrozenContextControl',dict(pretrain=False,freeze_encoder=True,joint_pc=False)),
          ('E224_MaskedAdaptedContextControl',dict(pretrain=True,freeze_encoder=False,joint_pc=False))]
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf-8'))
    proposal=dict(time=datetime.now(timezone.utc).isoformat(),jobs=12,configurations_and_controls=4,
      source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_05.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),
      mechanism='Whole-field masked reconstruction learns fit-input relations before supervised fit-local label context. Entire field groups are hidden, never one ramp channel alone.',
      paired_controls=['E221 vs E223 isolates feature pretraining with frozen encoder','E222 vs E224 isolates joint PC with adapted encoder','E224 vs E221 isolates supervised adaptation after identical feature pretraining'],
      inference='No query labels or query-to-query context. No query inputs in feature pretraining; fixed100 epoch budget within current selection fit or outer refit fit.',
      supervised_epoch_selection='Internal selection only; final refit receives fixed settings. No official receipt values enter fitting, calibrating or scheduling reward.',
      status='tested and frozen; accuracy unknown',engineering_tests=6,reused_dev=True,external_weights_or_data=False,
      learned_mechanism_designed_by_Codex=True,complete_paper_system=False)
    save(ROOT/'BATCH_06_PROPOSAL.json',proposal)
    for a,(identity,config) in enumerate(arms):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;m=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=identity+'__'+fold,experiment_id=identity,module='masked_context.py',config=config,root=str(ROOT),fold=fold,seed=261002,
              hypothesis=proposal['mechanism'],order=500+a*3+f,source_directory=str(source),source_files=files,source_hash=digest,
              dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=m['parent_recipe_hash'],
              parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
              feedback_sha256=sha(ROOT/'REVIEW_05.json'),proposal_sha256=sha(ROOT/'BATCH_06_PROPOSAL.json'),created_at=datetime.now(timezone.utc).isoformat(),
              exploration_policy=policy['selected_policy'],protected_new_learning_objective=True,
              claims_scope='LOCAL ONLY; repeated dev; pretraining exclusively on current fit inputs',official_scores_used_for_fit_calibration_or_reward=False)
            p=ROOT/'jobs'/(job['job_id']+'.json')
            if p.exists():raise ValueError('Duplicate queue insertion')
            save(p,job)
    print(json.dumps({k:proposal[k] for k in ('jobs','source_hash','feedback_sha256','engineering_tests','status')}))
if __name__=='__main__':prepare()
