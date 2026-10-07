"""Freeze label-clamped PC learning with direct and fit-bound warm controls."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,os,shutil
ROOT=Path(__file__).resolve().parent

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
 tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(tmp,p)

def prepare():
 review=json.loads((ROOT/'REVIEW_10.json').read_text('utf-8'))
 if len(review['observed'])!=15:raise ValueError('Review actual partition/PC outcomes first')
 policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf-8'))
 origins={name:ROOT/name for name in ('label_clamped_pc.py','partition_attention.py','member_objective.py','model_common.py')}
 origins['experiment_worker.py']=ROOT/'warm_worker_template.py'
 files={name:sha(p) for name,p in origins.items()};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
 source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
 for name,p in origins.items():
  target=source/name
  if target.exists() and sha(target)!=files[name]:raise ValueError('Immutable source changed')
  if not target.exists():shutil.copyfile(p,target)
 arms=[
  ('E244_FieldAttentionLabelClampedPC',dict(backbone='field_attention',target_mode='direct',label_clamped=True)),
  ('E245_FieldAttentionFreePCControl',dict(backbone='field_attention',target_mode='direct',label_clamped=False)),
  ('E246_IndependentMLPLabelClampedPC',dict(backbone='mlp',target_mode='direct',label_clamped=True)),
  ('E247_IndependentMLPFreePCControl',dict(backbone='mlp',target_mode='direct',label_clamped=False)),
  ('E248_WarmHiddenLabelClampedTimePC',dict(backbone='warm_latents',target_mode='time_residual',label_clamped=True,max_epochs=100)),
  ('E249_WarmHiddenFreeTimePCControl',dict(backbone='warm_latents',target_mode='time_residual',label_clamped=False,max_epochs=100))]
 proposal=dict(time=datetime.now(timezone.utc).isoformat(),jobs=18,configurations_and_controls=6,source_hash=digest,
  feedback_sha256=sha(ROOT/'REVIEW_10.json'),policy_sha256=sha(ROOT/'POLICY_STATE.json'),
  mechanism='Fit-label-clamped latent inference and energy ranking of correct vs within-minibatch mismatched fit-label pairs, in addition to physical-target L1 supervision. Free query inference remains label-free joint latent/target updates. Frozen fit-bound expert hidden activations provide a different representation for Time-only OOF residual correction.',
  causal_rationale='Previous partitionPC reduced energy on every fold but K3 only beat K0 on1/3 direct and1/3 residual folds. Its agreement energy is not calibrated to true targets. Train the energy landscape on fit-label pairings rather than extending K or tuning the same architecture. Partition Attention also lost the simpler partition model across3 folds.',
  controls=['E244/E245 share field-token Attention, decoder, free inference, seed and budget; only fit label-clamped/ranking energy vs free consistency objective differs.',
   'E246/E247 share independent MLP origin and exact same learning contrast.',
   'E248/E249 share all13 of19 W07 fit-bound hidden expert tensors, frozen expert bodies, fit-only feature moments, Time OOF residual origin and epoch0 parent identity; only energy supervision differs.',
   'K0/K1/K3 uses a single checkpoint diagnostically. Query outcomes never select steps, epochs or label pairings.'],
  controls_limit='Clamped energy changes the training objective and label-pair latent phases, not solely network width or inference K. Direct vs warm origins also differ representation/target scope, so they are not an isolated backbone comparison.',
  supervision='Correct and permuted targets belong only to current fit minibatches; label states are fixed while latent states update. Both phases use same step count. Query targets are evaluation-only; inner selection chooses epoch; fixed refit rebuilds warm feature statistics and uses its explicitly fit-bound weights. Iron remains the exact parent column for Time-only branches.',
  energy_definition='Squared decoder residual plus latent-anchor penalty. Clamped-positive minus detached-free energy and softplus(correct-minus-wrong pairing energy) are original auxiliary objectives, not a proved likelihood or organizer scoring model.',
  warm_scope='13 of19 W07 pool, no deployed full-data teacher, no seven-network T2 equivalence claim. Per-field hidden tensor activations and median values are derived from fit-only weights, not query labels.',
  new_implementation_tests=9,status='tested and frozen; effectiveness unknown',LOCAL_ONLY=True,reused_dev=True,
  official_scores_used=False,complete_paper_Dream_RSI_RRSI=False,arbitrary_model_self_code=False,no_external_weights_or_data=True)
 save(ROOT/'BATCH_11_PROPOSAL.json',proposal)
 for i,(eid,cfg) in enumerate(arms):
  for f,fold in enumerate(('dev0','dev1','dev2')):
   parent=ROOT/'data/parents_w07'/fold;meta=json.loads((parent/'metadata.json').read_text('utf-8'))
   job=dict(job_id=eid+'__'+fold,experiment_id=eid,module='label_clamped_pc.py',config=cfg,root=str(ROOT),fold=fold,seed=261002,
    order=1000+i*3+f,source_directory=str(source),source_files=files,source_hash=digest,
    dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),
    parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
    feedback_sha256=sha(ROOT/'REVIEW_10.json'),proposal_sha256=sha(ROOT/'BATCH_11_PROPOSAL.json'),created_at=datetime.now(timezone.utc).isoformat(),
    exploration_policy=policy['selected_policy'],protected_new_learning_mechanism=True,hypothesis=proposal['mechanism'],
    claims_scope='LOCAL ONLY; reused development; same W07 recipe; fit-label energy supervision and frozen expert representations',official_scores_used_for_fit_calibration_or_reward=False)
   if cfg['backbone']=='warm_latents':
    job.update(requires_warm_experts=True,warm_manifest_sha256=sha(ROOT/'data/warm_experts'/fold/'manifest.json'),warm_scope=proposal['warm_scope'])
   path=ROOT/'jobs'/(job['job_id']+'.json')
   if path.exists():raise ValueError('Duplicate insertion')
   save(path,job)
 print(json.dumps(dict(jobs=18,source_hash=digest,status=proposal['status'])))
if __name__=='__main__':prepare()
