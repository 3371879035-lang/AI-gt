"""Feedback-driven relation attention, not another member fine-tune sweep."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,shutil,os
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8');os.replace(tmp,p)
def prepare():
    observed=[]
    for p in sorted((ROOT/'results').glob('E21[567]*.json')):
        r=json.loads(p.read_text('utf-8'));curves=json.loads(Path(r['curves_path']).read_text('utf-8'))
        observed.append(dict(job_id=r['job_id'],result_sha256=sha(p),fold=r['fold'],experiment_id=r['experiment_id'],
          parent_delta=r['score_delta_vs_same_local_parent'],selected_settings=r['selected_settings'],
          initial=curves['selection'][0],best=min(curves['selection'],key=lambda v:v['selection_time_mae']),last=curves['selection'][-1]))
    if len(observed)!=9:raise ValueError('Await all actual member-learning comparisons')
    review=dict(time=datetime.now(timezone.utc).isoformat(),observed=observed,
      diagnosis=['Separate member supervision improves two of three folds very slightly, not reliably over corrected pooled control. Stop its current recipe rather than launch seed/lr variants.',
                 'Corrected pooled control has +.001645/0/+.003939 point matched-parent deltas; selection improvements fade at later epochs while training improves. This is weak local evidence, not an official gain or a first-place candidate.',
                 'The new representation is a labeled row-context relation network: pair values may transfer nonself residuals beyond a convex neighborhood average. Its PC arm couples target and latent states; its learned-distance-only arm isolates value transfer.'],
      engineering_fix_before_freeze='Two PC tests caught CPU cdist lacking second derivatives. Use polynomial squared distances and separate state nodes before freezing. The first failed tests are engineering evidence, not research scores.',
      source_of_hypothesis='Codex review of actual warm/ModernNCA/local-Taylor outcomes plus TabR primary source; self-written contextual model, not external pretrained TabPFN',
      official_scores_used=False,reused_dev=True,full_Dream_RSI_RRSI_system=False)
    save(ROOT/'REVIEW_04.json',review)
    save(ROOT/'reviewed_jobs.json',[p.stem for p in sorted((ROOT/'results').glob('*.json'))])
    names=['experiment_worker.py','model_common.py','context_training.py','context_attention.py']
    files={n:sha(ROOT/n) for n in names};digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    source=ROOT/'snapshots'/digest[:20];source.mkdir(parents=True,exist_ok=True)
    for n in names:
        p=source/n
        if p.exists() and sha(p)!=files[n]:raise ValueError('Frozen source changed')
        if not p.exists():shutil.copyfile(ROOT/n,p)
    policy=json.loads((ROOT/'POLICY_STATE.json').read_text('utf-8'))
    arms=[('E218_RelationContextAttention',dict(pair_values=True,joint_pc=False)),
          ('E219_RelationContextAttentionJointPC',dict(pair_values=True,joint_pc=True)),
          ('E220_ContextWeightedMeanControl',dict(pair_values=False,joint_pc=False))]
    for a,(identity,config) in enumerate(arms):
        for f,fold in enumerate(('dev0','dev1','dev2')):
            parent=ROOT/'data/parents_w07'/fold;m=json.loads((parent/'metadata.json').read_text('utf-8'))
            job=dict(job_id=identity+'__'+fold,experiment_id=identity,module='context_attention.py',config=config,root=str(ROOT),fold=fold,seed=261002,
              hypothesis=review['diagnosis'][-1],order=400+a*3+f,source_directory=str(source),source_files=files,source_hash=digest,
              dataset_sha256=sha(ROOT/'data/dataset.npz'),protocol_sha256=sha(ROOT/'data/protocol.json'),parent_recipe_hash=m['parent_recipe_hash'],
              parent_prediction_sha256=sha(parent/'predictions.npz'),parent_metadata_sha256=sha(parent/'metadata.json'),
              feedback_sha256=sha(ROOT/'REVIEW_04.json'),created_at=datetime.now(timezone.utc).isoformat(),
              exploration_policy=policy['selected_policy'],protected_new_mechanism_budget=True,
              claims_scope='LOCAL ONLY; repeated dev; fit-only nonself labeled residual context',official_scores_used_for_fit_calibration_or_reward=False)
            p=ROOT/'jobs'/(job['job_id']+'.json')
            if p.exists():raise ValueError('Duplicate queue insertion')
            save(p,job)
    record=dict(jobs=9,mechanisms_and_controls=3,source_hash=digest,feedback_sha256=sha(ROOT/'REVIEW_04.json'),status='frozen',tests_passed_before_queue=5)
    save(ROOT/'BATCH_05_PROPOSAL.json',record);print(json.dumps(record))
if __name__=='__main__':prepare()
