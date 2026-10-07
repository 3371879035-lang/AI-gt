"""Feedback-driven interaction partition/Attention/PC experiment and controls."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,os
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
 tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(tmp,p)

def prepare():
 review=json.loads((ROOT/'REVIEW_09.json').read_text('utf-8'))
 if len(review['observed'])!=18:raise ValueError('Read actual sharpness/evidence results first')
 policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf-8'))
 files={n:sha(ROOT/n) for n in ('partition_attention.py','model_common.py','experiment_worker.py')}
 digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
 source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
 for n in files:
  p=source/n
  if p.exists() and sha(p)!=files[n]:raise ValueError('Frozen source differs')
  if not p.exists():shutil.copyfile(ROOT/n,p)
 arms=[
  ('E239_LearnedObliviousPartitions',dict(learn_routing=True,use_attention=False,use_pc=False,target_mode='direct')),
  ('E240_FixedPartitionControl',dict(learn_routing=False,use_attention=False,use_pc=False,target_mode='direct')),
  ('E241_InteractionPartitionAttention',dict(learn_routing=True,use_attention=True,use_pc=False,target_mode='direct')),
  ('E242_InteractionPartitionAttentionJointPC',dict(learn_routing=True,use_attention=True,use_pc=True,target_mode='direct')),
  ('E243_ResidualPartitionAttentionJointPC',dict(learn_routing=True,use_attention=True,use_pc=True,target_mode='parent_residual'))]
 proposal=dict(time=datetime.now(timezone.utc).isoformat(),jobs=15,configurations_and_controls=5,
  feedback_sha256=sha(ROOT/'REVIEW_09.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),sources={'partition_attention.py':digest},
  mechanism='Fit-trained sparse oblique oblivious partitions create higher-order interaction tokens. Attention operates over partition states rather than individual affine fields. Explicit joint latent/target PC tests inference correction; absolute-target and legal OOF-residual origins test representation vs weak residual learning.',
  rationale='SAM fails to rescue direct field Attention across folds; ARD global quadratic interactions improve their additive control but both direct fit and query remain poor. Change representation instead of further radius/seed/degree sweeps. Keep tiny positive warm-SAM evidence as an unconfirmed later candidate.',
  paired_controls=['E239/E240 isolate learned routing versus fixed random routing with trainable leaves and identical head/budget.',
    'E239/E241 compare partition embedding MLP and within-row Attention over the same partition budget.',
    'E241/E242 isolate added decoder, joint PC states and intermediate/energy training losses; not merely K tuning.',
    'E242/E243 compare absolute-target and fold-local parent-residual learning origins.',
    'For PC jobs K0/K1/K3 evaluate one checkpoint diagnostically; outer outcomes never choose K/epoch.'],
  architecture_only=True,not_exact_NODE_reproduction=True,
  differences_from_paper=['Original sparsemax instead of entmax feature selector; sigmoid split probabilities instead of entmoid.',
   'One CPU-scaled partition bank plus learned leaf embeddings; optional explicit within-row Attention and joint PC, not the paper full multi-layer ensemble.'],
  primary_sources=['https://arxiv.org/abs/1909.06312','https://github.com/Qwicen/node'],
  no_external_data_or_weights=True,engineering_tests=11,supervision='All preprocessing, thresholds, routing, leaves and targets fit on current fit only. Inner selection chooses epochs; fixed refit reconstructs from its own fit. No label context, query-label teacher or selection-dependent preprocessing.',
  policy_change='Replace formerly constant policy winner with actual chronological-prefix ordering and observed-suffix serial-budget replay selection. Latest observed mutation stall_escape wins area .0042086 vs exploitation .0039438 and protected .0007022. This is finite handwritten policy search over reused nodes, not autonomous arbitrary code or new worlds.',
  allocation='All five configurations are protected new representation/control work; one fifth of jobs tests a separate residual origin. No rejected historical recipe is rerun just to fill a seed budget.',
  status='tested and frozen; accuracy unknown',official_scores_used=False,reused_dev=True,complete_paper_dream_system=False,arbitrary_model_self_code=False)
 save(ROOT/'BATCH_10_PROPOSAL.json',proposal)
 for i,(eid,cfg) in enumerate(arms):
  for f,fold in enumerate(('dev0','dev1','dev2')):
   parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf-8'))
   job=dict(job_id=eid+'__'+fold,experiment_id=eid,module='partition_attention.py',config=cfg,root=str(ROOT),fold=fold,seed=261002,
    order=900+i*3+f,source_directory=str(source),source_files=files,source_hash=digest,
    dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
    parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
    feedback_sha256=sha(ROOT/'REVIEW_09.json'),proposal_sha256=sha(ROOT/'BATCH_10_PROPOSAL.json'),created_at=datetime.now(timezone.utc).isoformat(),
    exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
    claims_scope='LOCAL ONLY; reused development; same fold-local W07; protected new partition representation',official_scores_used_for_fit_calibration_or_reward=False)
   p=ROOT/'jobs'/(job['job_id']+'.json')
   if p.exists():raise ValueError('Duplicate job insertion')
   save(p,job)
 print(json.dumps(dict(jobs=15,source_hash=digest,status=proposal['status'])))
if __name__=='__main__':prepare()
