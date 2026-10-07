"""Root zero-fit audit of every fixed-clock dev1 curve and eight fresh restores."""
from pathlib import Path
import json,hashlib,datetime,math,statistics
R=Path(__file__).resolve().parents[1];H=R/'model_dream/frozen_companion_fixed26_767640b47ce4/actual_engineering'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
pair=read(H/'PAIR_REPORT.json');assert pair['status']=='COMPLETE_PAIRED_INTERNAL_ENGINEERING'
arms={};bindings={};receipts=0;inits=[];orders=[];start_times=[];end_times=[]
for a in ('detached_companion','shared_companion'):
 d=H/'PRIVATE'/a;c=read(d/'CURVES.json');di=read(d/'DIAGNOSTICS.json');fit=read(d/'FIT_COMPLETE.json');rep=read(d/'REPORT.json');fr=read(d/'FIT_ONLY_REPORT.json');routes={}
 assert rep['status']=='COMPLETE_AFTER_ZERO_FIT_COLD_RESUME' and rep['new_fit_calls']==0 and not rep['outer_scored']
 assert not (d/'FAILURE.json').exists() and fit['selected_settings']['epochs']==26
 for stage,rows,updates in (('selection',1101,234),('refit',1377,286)):
  for rel,h in read(d/(stage+'_PERSISTED.json'))['file_sha256'].items():assert sha(d/rel)==h,(a,stage,rel)
  ds=di[stage];qs=c[stage];rr=ds['gradient_route_first_minibatch']
  assert ds['fit_rows']==rows and ds['query_labels_in_gradient'] is False and ds['support_parent_used'] is False and ds['auxiliary_served'] is False
  assert ds['actual_passes']==26==len(qs)-1 and ds['optimizer_updates']==updates and ds['extra_gradient_probe_vjps']==52==2*len(rr)
  assert ds['fixed_clock_replication'] and not ds['inner_labels_used_for_checkpoint'] and not ds['inner_labels_used_for_early_stop'] and not ds['inner_labels_forwarded_to_backend']
  assert ds['memory_rows']==rows and all(z['fit_floor_count']==0 and math.isfinite(z['fit_time_mae_min']) for z in qs)
  assert [z['epoch'] for z in qs]==list(range(27)) and all(z['fit_self_support_labels_excluded'] for z in qs)
  if stage=='selection':assert all('selection_time_mae_min' not in z for z in qs[1:-1]) and ds['intermediate_inner_metrics_not_computed']
  assert rr[0]['primary_shared_L2']==0 and all(z['detached']==(a=='detached_companion') for z in rr)
  if a=='detached_companion':assert all(z['companion_shared_L2']==0 for z in rr)
  else:assert rr[0]['companion_shared_L2']>0
  cos=[z['cosine'] for z in rr if z['cosine'] is not None]
  routes[stage]=dict(rows=len(rr),first=rr[0],last=rr[-1],negative_cosines=sum(z<0 for z in cos),defined_cosines=len(cos),mean_cosine=statistics.mean(cos) if cos else None,max_companion_grad=max(z['companion_shared_L2'] for z in rr),max_primary_grad=max(z['primary_shared_L2'] for z in rr),diagnostic_vjp=52)
 assert fit['actual_passes']==52 and fit['optimizer_updates']==520 and set(rep['cold'])=={'selected','selection_terminal','refit','refit_terminal'}
 for label,v in rep['cold'].items():
  assert v['same_order_same_cold_exact'] and v['same_order_fresh_cold_exact'] and v['row_reorder_maxabs']<=v['row_reorder_atol']
  rs=list((d/(label+'_COLD_ATTEMPTS')).glob('*/RECEIPT.json'));assert len(rs)==1
  for p in rs:
   v=read(p);assert v['model_sha256']==sha(d/(label+'.pt')) and v['input_sha256']==sha(d/(label+'_INPUT.npz')) and v['output_sha256']==sha(p.parent/'FRESH.npy') and v['new_fit_calls']==0 and v['target_free']
   assert v['identity']['helper_sha256']==sha(H/'run.py') and v['identity']['source_sha256']==sha(H.parent/'source.py')
   receipts+=1;bindings[str(p.relative_to(R)).replace('\\','/')]=sha(p)
 probes={s:read(d/(s+'_FIXED_PROBE.json')) for s in ('selection','refit')}
 assert all(v['training_detach_flag_serving_toggle']['max_abs_min']==0 for sp in probes.values() for v in sp.values())
 q=c['selection'];arms[a]=dict(clock=26,selection_fit_rows=1101,refit_rows=1377,actual_passes=52,optimizer_updates=520,parent_inner_mae_min=q[0]['selection_time_mae_min'],fixed_inner_mae_min=q[-1]['selection_time_mae_min'],change_vs_parent_min=q[-1]['selection_time_mae_min']-q[0]['selection_time_mae_min'],initial_fit_min=q[0]['fit_time_mae_min'],terminal_fit_min=q[-1]['fit_time_mae_min'],own_refit_initial_fit_min=c['refit'][0]['fit_time_mae_min'],own_refit_terminal_fit_min=c['refit'][-1]['fit_time_mae_min'],routes=routes,cold=rep['cold'],fit_seconds=fr['seconds'],peak_fit_rss_gib=fr['peak_rss_gib'],minimum_free_gib=fr['resources']['minimum_free_gib'])
 inits.append(fit['initial_parameter_sha256']);orders.append(fit['permutation_hashes']);start=read(d/'START.json')['create_time'];start_times.append(start);end_times.append(start+fr['seconds'])
 for n in ('START.json','CURVES.json','DIAGNOSTICS.json','FIT_COMPLETE.json','FIT_ONLY_REPORT.json','REPORT.json','selection_FIXED_PROBE.json','refit_FIXED_PROBE.json'):bindings[str((d/n).relative_to(R)).replace('\\','/')]=sha(d/n)
assert inits[0]==inits[1] and orders[0]==orders[1] and receipts==8
overlap=max(0,min(end_times)-max(start_times));assert overlap>0
v=dict(status='ROOT_REVIEWED_COMPLETE_FIXED26_DEV1_REPLICATION_SHARED_BEATS_CONTROL_NOT_PARENT',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),family='MODEL_DREAM_PHYSICAL_COMPANION_FIXED26_REPLICATION',problem_id='P2',complete_internal_pair=True,actual_fit_calls=4,total_actual_passes=104,total_optimizer_updates=1040,extra_diagnostic_VJPs=208,actual_fresh_cold_receipts=8,arms=arms,same_initial_parameters_and_shuffle=True,fit_process_overlap_seconds=overlap,shared_minus_control_inner_min=arms['shared_companion']['fixed_inner_mae_min']-arms['detached_companion']['fixed_inner_mae_min'],clock_chosen_on='Exposed dev0 shared selected26; dev1 labels endpoint comparison only, historicaldev1 reused',all_evidence_sha256=bindings,findings=['Same26 dev1 shared4.721399 vsdetached5.004208, but parent4.711317 remainsbetter','Shared fit moves4.881478 to4.836291 while detached4.276641; shared supervision limits fitted correction, not yet established uniquely useful signal','Two actual fit-only processes overlap; both exit before eight serial zero-fit fresh cold checks','Fixed26 bypassed inner checkpoint/earlystop; only inner epoch0/26 measured; 1040updates actually executed'],disposition='NO_CANDIDATE; shared control advantage repeats but parentgain doesnot repeat; autonomous model must inspect conflict/usefulness and change real supervision or representation ratherthan clock/weight scan',outer_scored=False,candidate_created=False,new_official_score=None,policy_reward_emitted=False)
p=R/'reviews/PHYSICAL_COMPANION_FIXED26_ROOT_ENGINEERING_RESULT_REVIEW.json';put(p,v)
lp=R/'model_execution/ENGINEERING_REVIEW_LEDGER.json';ledger=read(lp);ev=dict(event_id='MODEL_PHYSICAL_COMPANION_FIXED26_DEV1_COMPLETE_INTERNAL_PAIR',family=v['family'],problem_id='P2',family_complete=True,complete_internal_pair=True,metric_scope='fixed_clock_reuseddev1_inner_ownrefit_only',root_review_sha256=sha(p),outer_scored=False,policy_reward_emitted=False,time=v['time']);put(lp,[x for x in ledger if x.get('event_id')!=ev['event_id']]+[ev])
public={k:v[k] for k in ('status','time','family','actual_fit_calls','total_actual_passes','total_optimizer_updates','extra_diagnostic_VJPs','actual_fresh_cold_receipts','fit_process_overlap_seconds','shared_minus_control_inner_min','clock_chosen_on','findings','disposition','outer_scored','candidate_created')};public['arms']={a:{k:x[k] for k in ('clock','actual_passes','optimizer_updates','parent_inner_mae_min','fixed_inner_mae_min','change_vs_parent_min','initial_fit_min','terminal_fit_min','own_refit_initial_fit_min','own_refit_terminal_fit_min','fit_seconds','peak_fit_rss_gib','minimum_free_gib')} for a,x in arms.items()};public['private_root_review_sha256']=sha(p);put(R/'reviews/PHYSICAL_COMPANION_FIXED26_PUBLIC_COMPACT.json',public)
print(json.dumps(public,ensure_ascii=False))
