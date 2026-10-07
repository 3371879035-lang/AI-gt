"""Freeze explicitly designed mechanism comparisons, not a parameter sweep."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,shutil

ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')

def freeze():
    names=['experiment_worker.py','full_input_pc.py','independent_interactions.py','joint_experts.py']
    files={name:sha(ROOT/name) for name in names}
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for name in names:
        if not (source/name).exists():shutil.copyfile(ROOT/name,source/name)
        if sha(source/name)!=files[name]:raise ValueError('Snapshot modified')
    # Each pair changes a learning mechanism, with the same fold and seed.
    arms=[
      ('E101_JointBodies','joint_experts.py',dict(freeze_bodies=False,max_epochs=150,batch_size=128,learning_rate=.0003,weight_decay=0.),
       'All13 actual fit-local pool bodies and median heads plus unrestricted cross-expert coupling learn final Time; exact W07 comparison'),
      ('E102_AttentionJointPC','full_input_pc.py',dict(use_attention=True,use_pc=True,max_epochs=200),
       'From-scratch full-field Attention with latent/target PC unrolling and intermediate target supervision; both physical targets'),
      ('E103_IndependentJointPC','full_input_pc.py',dict(use_attention=False,use_pc=True,max_epochs=200),
       'Independent full-field MLP/flatten representation with joint latent/target predictive coding; no champion input'),
      ('E104_IndependentMaskedInteractions','independent_interactions.py',dict(aux_weight=.05,max_epochs=200),
       'Learned Fourier field and all-pair multiplicative joint target representation with training-only masked reconstruction'),
      ('E105_FrozenBodiesControl','joint_experts.py',dict(freeze_bodies=True,max_epochs=150,batch_size=128,learning_rate=.0003,weight_decay=0.),
       'Same13 warm experts/coupling and objective, freeze body to isolate benefit of body learning'),
      ('E106_AttentionDirectControl','full_input_pc.py',dict(use_attention=True,use_pc=False,max_epochs=200),
       'Same Attention origin without predictive-coding inference; independently selected epoch, not step choice on outer query'),
      ('E107_IndependentDirectControl','full_input_pc.py',dict(use_attention=False,use_pc=False,max_epochs=200),
       'Same independent full-field origin without predictive-coding inference'),
      ('E108_IndependentInteractionsControl','independent_interactions.py',dict(aux_weight=0.,max_epochs=200),
       'Same full-field multiplicative joint origin without masked auxiliary representation objective')]
    audit=json.loads((ROOT/'INPUT_AUDIT.json').read_text('utf-8'))
    proposal=[]
    for index,(identity,module,config,hypothesis) in enumerate(arms):
        for fold_no,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold
            meta=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=identity+'__'+fold,experiment_id=identity,module=module,config=config,hypothesis=hypothesis,
                root=str(ROOT),fold=fold,seed=261002,order=index*3+fold_no,
                source_directory=str(source),source_files=files,source_hash=digest,
                dataset_sha256=audit['dataset_sha256'],protocol_sha256=audit['protocol_sha256'],
                parent_recipe_hash=meta['parent_recipe_hash'],parent_prediction_sha256=sha(parent/'predictions.npz'),
                parent_metadata_sha256=sha(parent/'metadata.json'),
                claims_scope='LOCAL ONLY; reused historical development; structural hypothesis not proven gain',
                official_scores_used_for_fit_calibration_or_reward=False,created_at=datetime.now(timezone.utc).isoformat())
            if module=='joint_experts.py':job['warm_manifest_sha256']=sha(ROOT/'data/warm_experts'/fold/'manifest.json')
            path=ROOT/'jobs'/(job['job_id']+'.json')
            if path.exists() and json.loads(path.read_text('utf-8'))['source_hash']!=digest:
                raise ValueError('Existing immutable job cannot be replaced')
            if not path.exists():save(path,job)
        proposal.append(dict(experiment_id=identity,module=module,config=config,hypothesis=hypothesis,folds=['dev0','dev1','dev2']))
    result=dict(status='frozen_finite_batch',jobs=24,distinct_mechanism_arms=8,source_hash=digest,
        experiments=proposal,no_parameter_sweep=True,required_improvement_to_execute=None,
        scientific_automatic_hypothesis_generation=False,source_design_by='Current Codex after verified prior failure audit',
        official_receipts_not_policy_reward=True,ended_prior_session_not_resumed=True,
        finite_stop_rule='Drain these24 jobs then exit; do not start a new batch without Codex feedback',
        reserve_memory_gb=5.,worker_threads=1,other_research_processes_not_stopped=True)
    save(ROOT/'FIRST_BATCH.json',result)
    return result

if __name__=='__main__':print(json.dumps(freeze(),ensure_ascii=False))
