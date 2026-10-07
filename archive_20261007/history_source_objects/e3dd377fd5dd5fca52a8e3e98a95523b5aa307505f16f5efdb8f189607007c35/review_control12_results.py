"""Zero-fit review of locked-clock replication, all curves and eight fresh loads."""
from pathlib import Path
import json,hashlib,datetime,math
R=Path(__file__).resolve().parents[1]
H=R/'model_dream/frozen_control12_92ccc48c3b83/actual_engineering'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
pair=read(H/'PAIR_REPORT.json');assert pair['status']=='COMPLETE_PAIRED_INTERNAL_ENGINEERING'
arms={};bindings={};receipts=0
for a,clock in [('parent0',0),('control12',12)]:
 d=H/'PRIVATE'/a;c=read(d/'CURVES.json');di=read(d/'DIAGNOSTICS.json');fit=read(d/'FIT_COMPLETE.json');rep=read(d/'REPORT.json');fr=read(d/'FIT_ONLY_REPORT.json')
 assert rep['status']=='COMPLETE_AFTER_ZERO_FIT_COLD_RESUME' and rep['new_fit_calls']==0 and not rep['outer_scored'] and not (d/'FAILURE.json').exists()
 assert fit['selected_settings']['epochs']==clock and fit['actual_passes']==fit['optimizer_updates']==2*clock
 for stage,rows in [('selection',1101),('refit',1377)]:
  for rel,h in read(d/(stage+'_PERSISTED.json'))['file_sha256'].items():assert sha(d/rel)==h
  ds=di[stage];qs=c[stage]
  assert ds['fit_rows']==rows and not ds['query_labels_in_fit'] and not ds['query_features_in_fit'] and ds['Iron_serving_unchanged']
  assert ds['actual_passes']==ds['optimizer_updates']==clock and len(qs)==clock+1
  assert not ds['selection_labels_used_for_checkpoint_and_stop'] and ds['selection_stale_epochs']==0
  assert [q['epoch'] for q in qs]==list(range(clock+1)) and all(math.isfinite(q['fit_time_mae_min']) for q in qs)
  if stage=='selection':
   assert math.isfinite(qs[-1]['locked_terminal_inner_mae_min'])
   assert all('selection_time_mae_min' not in q and 'locked_terminal_inner_mae_min' not in q for q in qs[1:-1])
 assert set(rep['cold'])=={'selected','selection_terminal','refit','refit_terminal'}
 for label,v in rep['cold'].items():
  assert v['same_order_same_cold_exact'] and v['same_order_fresh_cold_exact'] and v['row_reorder_maxabs']<=v['row_reorder_atol']
  rs=list((d/(label+'_COLD_ATTEMPTS')).glob('*/RECEIPT.json'));assert len(rs)==1
  for p in rs:
   z=read(p);assert z['model_sha256']==sha(d/(label+'.pt')) and z['input_sha256']==sha(d/(label+'_INPUT.npz')) and z['output_sha256']==sha(p.parent/'FRESH.npy') and z['new_fit_calls']==0 and z['target_free']
   assert z['identity']['helper_sha256']==sha(H/'run.py') and z['identity']['source_sha256']==sha(H.parent/'main.py')
   receipts+=1;bindings[str(p.relative_to(R)).replace('\\','/')]=sha(p)
 q=c['selection'];base=q[0]['selection_time_mae_min'];end=q[-1]['locked_terminal_inner_mae_min']
 arms[a]=dict(fixed_epoch=clock,actual_passes=fit['actual_passes'],optimizer_updates=fit['optimizer_updates'],parent_inner_mae_min=base,locked_terminal_inner_mae_min=end,change_vs_parent_min=end-base,selection_fit_initial_min=q[0]['fit_time_mae_min'],selection_fit_terminal_min=q[-1]['fit_time_mae_min'],own_refit_fit_initial_min=c['refit'][0]['fit_time_mae_min'],own_refit_fit_terminal_min=c['refit'][-1]['fit_time_mae_min'],peak_fit_rss_gib=fr['peak_rss_gib'],fit_seconds=fr['seconds'],minimum_free_gib=fr['resources']['minimum_free_gib'])
 for n in ('CURVES.json','DIAGNOSTICS.json','FIT_COMPLETE.json','FIT_ONLY_REPORT.json','REPORT.json','selection_FIXED_PROBE.json','refit_FIXED_PROBE.json'):bindings[str((d/n).relative_to(R)).replace('\\','/')]=sha(d/n)
assert receipts==8 and arms['parent0']['parent_inner_mae_min']==arms['control12']['parent_inner_mae_min']
v=dict(status='ROOT_REVIEWED_COMPLETE_CONTROL12_DEV1_REPLICATION_NOT_PARENT_GAIN',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),family='MODEL_DREAM_PARENT_AFFINE_PHYSICAL_L1_LOCKED12_REPLICATION',problem_id='P2',complete_internal_pair=True,actual_fit_calls=4,total_actual_passes=24,total_optimizer_updates=24,actual_fresh_cold_receipts=8,arms=arms,all_evidence_sha256=bindings,findings=['Fixed12 chosen on observed dev0 is evaluated once on reuseddev1; no epoch choice or intermediate inner feedback ondev1','Control12 endpoint4.7317712628min exceeds parent4.7113169554min by0.0204543074min; formerdev0 gain doesnot replicate','Both ownfit losses fall, body and head move; 24 real optimizerupdates, not untrained mechanism','All8freshcold exact same-order; no outerlabels or officialscores'],disposition='STOP fixedparent-affine physicalL1 recipe; no seed/lr/clock rescue or official submission. Autonomous next mechanism must account for failed transfer.',candidate_created=False,outer_scored=False,policy_reward_emitted=False,new_official_score=None)
p=R/'reviews/CONTROL12_ROOT_ENGINEERING_RESULT_REVIEW.json';put(p,v)
lp=R/'model_execution/ENGINEERING_REVIEW_LEDGER.json';ledger=read(lp);ev=dict(event_id='MODEL_CONTROL12_COMPLETE_INTERNAL_PAIR',family=v['family'],problem_id='P2',family_complete=True,complete_internal_pair=True,metric_scope='reuseddev1_fixed12_inner_ownrefit_only',root_review_sha256=sha(p),outer_scored=False,policy_reward_emitted=False,time=v['time']);put(lp,[x for x in ledger if x.get('event_id')!=ev['event_id']]+[ev])
public={k:x for k,x in v.items() if k!='all_evidence_sha256'};public['private_root_review_sha256']=sha(p);put(R/'reviews/CONTROL12_PUBLIC_COMPACT.json',public);print(json.dumps(public,ensure_ascii=False))
