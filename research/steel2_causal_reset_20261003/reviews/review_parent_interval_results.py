"""Read all actual interval curves and authenticate persisted/cold evidence; zero fits."""
import json,hashlib,datetime,math
from pathlib import Path
R=Path(__file__).resolve().parents[1];H=R/'model_dream/frozen_parent_interval_cd1ee4848593/actual_engineering'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def put(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
pair=read(H/'PAIR_REPORT.json');assert pair['status']=='COMPLETE_PAIRED_INTERNAL_ENGINEERING'
arms={};cs={};bindings={};receipts=0;inits=[];orders=[]
for a in ('nominal','interval'):
 d=H/'PRIVATE'/a;c=read(d/'CURVES.json');diag=read(d/'DIAGNOSTICS.json');fit=read(d/'FIT_COMPLETE.json');rep=read(d/'REPORT.json')
 assert not rep['outer_scored'] and not rep['outer_labels_decoded'] and not rep['convergence_proved']
 assert rep['status']=='COMPLETE_INTERNAL_PAIR_ARM_LOCAL_ONLY'
 for stage in ('selection','refit'):
  persist=read(d/(stage+'_PERSISTED.json'))
  for rel,h in persist['file_sha256'].items():assert sha(d/rel)==h,(a,stage,rel)
  qs=c[stage];ds=diag[stage]
  assert ds['actual_passes']==len(qs)-1 and not ds['query_labels_in_fit'] and not ds['query_features_in_fit']
  assert ds['fit_only_supervision'] and ds['Iron_serving_unchanged'] and not ds['retrospective_parent_world_used'] and not ds['uncertainty_estimated_from_inner_or_official']
  assert len(ds['total_preclip_gradient_norms'])==ds['optimizer_updates'] and all(math.isfinite(x) and x>=0 for x in ds['total_preclip_gradient_norms'])
  assert all(all(math.isfinite(z) for z in q.values() if isinstance(z,(int,float))) for q in qs)
  assert all(q['fit_floor_count']==q['interval_endpoint_floor_count']==0 for q in qs[1:])
  assert ds['selection_labels_used_for_checkpoint_and_stop']==(stage=='selection')
 q=c['selection'];best=min(q,key=lambda z:z['selection_time_mae_min']);assert best['epoch']==fit['selected_settings']['epochs']
 assert q[-1]['epoch']-best['epoch']==32 and c['refit'][-1]['epoch']==best['epoch']
 assert fit['actual_passes']==q[-1]['epoch']+c['refit'][-1]['epoch'] and fit['optimizer_updates']==q[-1]['optimizer_updates']+c['refit'][-1]['optimizer_updates']
 for label,v in rep['cold'].items():
  assert v['same_order_same_cold_exact'] and v['same_order_fresh_cold_exact'] and v['row_reorder_maxabs']<=v['row_reorder_atol']
  rs=list((d/(label+'_COLD_ATTEMPTS')).glob('*/RECEIPT.json'));assert len(rs)==1
  for p in rs:
   rv=read(p);assert rv['model_sha256']==sha(d/(label+'.pt')) and rv['input_sha256']==sha(d/(label+'_INPUT.npz')) and rv['output_sha256']==sha(p.parent/'FRESH.npy') and rv['new_fit_calls']==0 and rv['target_free']
   assert rv['identity']['helper_sha256']==sha(H/'run.py') and rv['identity']['source_sha256']==sha(H.parent/'main.py')
   receipts+=1;bindings[str(p.relative_to(R)).replace('\\','/')]=sha(p)
 assert len(rep['cold'])==4 and rep['resources']['minimum_free_gib']>=5
 arms[a]=dict(selected_epoch=best['epoch'],selection_epochs=q[-1]['epoch'],refit_epochs=c['refit'][-1]['epoch'],actual_passes=fit['actual_passes'],optimizer_updates=fit['optimizer_updates'],parent_inner_mae_min=q[0]['selection_time_mae_min'],selected_inner_mae_min=best['selection_time_mae_min'],change_vs_parent_min=best['selection_time_mae_min']-q[0]['selection_time_mae_min'],selected_fit_min=best['fit_time_mae_min'],selected_slope_abs_mean=best['parent_slope_abs_mean'],terminal=q[-1],own_refit_terminal=c['refit'][-1],runtime_minimum_free_gib=rep['resources']['minimum_free_gib'],peak_rss_gib=rep['peak_rss_gib'],cold=rep['cold'],gradient_norm_ranges={s:dict(min=min(diag[s]['total_preclip_gradient_norms']),max=max(diag[s]['total_preclip_gradient_norms']),count=len(diag[s]['total_preclip_gradient_norms'])) for s in ('selection','refit')})
 inits.append(fit['initial_parameter_sha256']);orders.append(fit['permutation_hashes']);cs[a]=c
 for name in ('CURVES.json','DIAGNOSTICS.json','FIT_COMPLETE.json','REPORT.json','selection_FIXED_PROBE.json','refit_FIXED_PROBE.json'):bindings[str((d/name).relative_to(R)).replace('\\','/')]=sha(d/name)
assert len(set(inits))==1 and orders[0]==orders[1][:len(orders[0])]
common=[dict(epoch=x['epoch'],interval_minus_nominal_fit_min=y['fit_time_mae_min']-x['fit_time_mae_min'],interval_minus_nominal_inner_min=y['selection_time_mae_min']-x['selection_time_mae_min'],nominal_slope_abs_mean=x.get('parent_slope_abs_mean',1),interval_slope_abs_mean=y.get('parent_slope_abs_mean',1)) for x,y in zip(cs['nominal']['selection'],cs['interval']['selection'])]
v=dict(status='ROOT_REVIEWED_COMPLETE_PARENT_INTERVAL_INTERNAL_PAIR_SMALL_DIFFERENCE_NOT_CANDIDATE',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),family='MODEL_DREAM_PARENT_INTERVAL_RESPONSE',problem_id='P1',actual_fit_calls=4,total_actual_passes=sum(z['actual_passes'] for z in arms.values()),total_optimizer_updates=sum(z['optimizer_updates'] for z in arms.values()),actual_fresh_cold_receipts=receipts,complete_internal_pair=True,arms=arms,common_clock_comparison=common,selected_interval_minus_nominal_min=arms['interval']['selected_inner_mae_min']-arms['nominal']['selected_inner_mae_min'],same_initial_parameters_shuffle_prefix=True,all_evidence_sha256=bindings,findings=['Interval objective actually reduces parent-response slope: terminal meanabs.907914 vsnominal1.005138; no observed prediction floors','Selected interval4.961353 vsnominal4.962405, tiny .001052minute difference with different selected clocks14vs4; both improve reused inner parent4.989936','Both terminal inner losses deteriorate while fit loss decreases; independent best-relative32stale stopping actually fires','All4fits ownfit prefixes and8fresh cold states pass, no lost-state or fit retry','Fixed1percent interval was prior specified and not derived from official or parent-world measurements'],limits=['One reused inner fold, no outer score/candidate/official gain or statistical claim','Different selected clocks and initial zeroheadbodygradient are explicit','Objective slope decrease does not prove parent-world migration is repaired','No convergence or global family exhaustion claim'],disposition='NO_RADIUS_SEED_OR_CLOCK_SWEEP; return complete mechanism feedback to autonomous model for causal decision',outer_scored=False,candidate_created=False,policy_reward_emitted=False)
p=R/'reviews/PARENT_INTERVAL_ROOT_ENGINEERING_RESULT_REVIEW.json';put(p,v)
lp=R/'model_execution/ENGINEERING_REVIEW_LEDGER.json';ledger=read(lp);ev=dict(event_id='MODEL_PARENT_INTERVAL_COMPLETE_INTERNAL_PAIR',family=v['family'],problem_id=v['problem_id'],family_complete=True,complete_internal_pair=True,metric_scope='one_reused_dev0_internal_selection_ownrefit_engineering',root_review_sha256=sha(p),policy_reward_emitted=False,outer_scored=False,time=v['time']);put(lp,[x for x in ledger if x.get('event_id')!=ev['event_id']]+[ev])
print(json.dumps(dict(status=v['status'],fits=4,epochs=v['total_actual_passes'],updates=v['total_optimizer_updates'],fresh=receipts,arms={a:dict(best=x['selected_inner_mae_min'],epoch=x['selected_epoch']) for a,x in arms.items()},difference=v['selected_interval_minus_nominal_min'])))
