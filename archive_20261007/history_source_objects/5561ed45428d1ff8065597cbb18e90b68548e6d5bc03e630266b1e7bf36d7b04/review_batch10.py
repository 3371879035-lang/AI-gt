import json,hashlib
from pathlib import Path
from datetime import datetime,timezone
r=Path(r'D:\AI+钢铁2\research\20261002_until22');observed=[]
for p in sorted((r/'results').glob('*.json')):
 v=json.loads(p.read_text('utf-8'))
 if not 239<=int(v['experiment_id'][1:4])<=243:continue
 cp=Path(v['curves_path']);seq=json.loads(cp.read_text('utf-8'))['selection'];ep=v['selected_settings']['epochs'];ix=sorted({0,len(seq)//2,len(seq)-1,next((i for i,q in enumerate(seq) if q['epoch']==ep),0)})
 observed.append(dict(job_id=v['job_id'],experiment_id=v['experiment_id'],fold=v['fold'],result_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),curves_sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),delta=v['score_delta_vs_same_local_parent'],metrics=v['metrics'],parent_metrics=v['parent_metrics'],train_metrics=v['train_metrics'],selection_metrics=v['selection_metrics'],settings=v['selected_settings'],representative_selection_curve=[seq[i] for i in ix],same_checkpoint_steps=v['same_checkpoint_steps']))
comparisons=[]
for f in ('dev0','dev1','dev2'):
 a={v['experiment_id']:v for v in observed if v['fold']==f}
 comparisons.append(dict(fold=f,learned_minus_fixed=a['E239_LearnedObliviousPartitions']['metrics']['score']-a['E240_FixedPartitionControl']['metrics']['score'],
  attention_minus_partition_mlp=a['E241_InteractionPartitionAttention']['metrics']['score']-a['E239_LearnedObliviousPartitions']['metrics']['score'],
  trained_pc_minus_no_pc=a['E242_InteractionPartitionAttentionJointPC']['metrics']['score']-a['E241_InteractionPartitionAttention']['metrics']['score']))
review=dict(time=datetime.now(timezone.utc).isoformat(),observed=observed,controls=comparisons,
 findings=['All15 are below same-fold local W07. Learned routing beats fixed routing by +1.009715/+1.323769/+1.094822 points, demonstrating a useful mechanism relative to its control, not a new champion.',
 'Attention over partition tokens loses to the simpler partition MLP on all3 folds; new interactions do not justify Attention complexity in this representation.',
 'Direct jointPC reduces its own energy across all3 folds, but same-checkpoint K3 only beats K0 on dev0 (+.002764); it loses dev1 (-.006019) and dev2 (-.038450). Residual PC K3 loses K0 on two folds and improves one. Energy decrease is not a guarantee of lower prediction error.',
 'Residual partitionPC selects epochs24/12/32 but remains -.002772/-.000843/-.008806 below W07; subsequent fit improvements worsen inner selection. Do not continue depth/K/seed tuning of this negative recipe.',
 'The current PC energy learns decoder agreement plus latent anchoring. Its target-state iterations can improve agreement without identifying the true conditional target; this motivates training energy with correctly paired fit targets, not merely self-consistency.'],
 next_causal_change='Compare label-clamped latent inference and energy ranking for correct fit (x,y) pairs versus within-fit permuted labels, against free-phase consistency-only controls. Use direct field Attention, independent MLP and frozen fit-bound W07 hidden expert representations for Time-only OOF residual prediction. Query targets are never inference inputs or energy supervision.',
 limitations=dict(LOCAL_ONLY=True,reused_development=True,no_untouched_confirm=True,official_scores_used=False,complete_paper_Dream_RSI_RRSI=False))
p=r/'REVIEW_10.json'
if p.exists():raise ValueError('Immutable review exists')
p.write_text(json.dumps(review,ensure_ascii=False,indent=2)+'\n','utf-8')
p=r/'reviewed_jobs.json';old=json.loads(p.read_text('utf-8'));p.write_text(json.dumps(sorted(set(old+[v['job_id'] for v in observed])),indent=2)+'\n','utf-8')
print(json.dumps(dict(observed=len(observed),controls=comparisons)))
