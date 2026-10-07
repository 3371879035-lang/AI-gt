"""Read every actual curve/route and authenticate all persisted fresh cold evidence; zero fits."""
from pathlib import Path
import json,hashlib,datetime,math,statistics
R=Path(__file__).resolve().parents[1];H=R/'model_dream/frozen_physical_companion_76c9c22153a6/adapter'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
pair=read(H/'PAIR_REPORT.json');assert pair['status']=='COMPLETE_PAIRED_INTERNAL_ENGINEERING'
arms={};curves={};bindings={};receipts=0;inits=[];orders=[]
for a in ('detached_companion','shared_companion'):
 d=H/'PRIVATE'/a;c=read(d/'CURVES.json');di=read(d/'DIAGNOSTICS.json');fit=read(d/'FIT_COMPLETE.json');rep=read(d/'REPORT.json');fr=read(d/'FIT_ONLY_REPORT.json');routes={}
 assert rep['status']=='COMPLETE_AFTER_ZERO_FIT_COLD_RESUME' and rep['new_fit_calls']==0 and not rep['outer_scored']
 for stage in ('selection','refit'):
  persist=read(d/(stage+'_PERSISTED.json'))
  for rel,h in persist['file_sha256'].items():assert sha(d/rel)==h,(a,stage,rel)
  ds=di[stage];qs=c[stage];rr=ds['gradient_route_first_minibatch']
  assert ds['query_labels_in_gradient'] is False and ds['support_parent_used'] is False and ds['auxiliary_served'] is False
  assert ds['actual_passes']==len(qs)-1 and ds['extra_gradient_probe_vjps']==2*len(rr)==2*ds['actual_passes']
  assert ds['memory_rows']==ds['fit_rows'] and all(z['fit_floor_count']==0 and math.isfinite(z['fit_time_mae_min']) for z in qs)
  assert rr[0]['primary_shared_L2']==0 and all(z['detached']==(a=='detached_companion') for z in rr)
  if a=='detached_companion':assert all(z['companion_shared_L2']==0 for z in rr)
  else:assert rr[0]['companion_shared_L2']>0
  cos=[z['cosine'] for z in rr if z['cosine'] is not None]
  routes[stage]=dict(first=rr[0],last=rr[-1],rows=len(rr),companion_norm_min=min(z['companion_shared_L2'] for z in rr),companion_norm_max=max(z['companion_shared_L2'] for z in rr),primary_norm_max=max(z['primary_shared_L2'] for z in rr),cosine_negative_count=sum(z<0 for z in cos),cosine_defined_count=len(cos),cosine_mean=statistics.mean(cos) if cos else None,extra_VJP_count=ds['extra_gradient_probe_vjps'],branch_motion_summary=ds['terminal_branch_parameter_motion'])
 q=c['selection'];best=min(q,key=lambda z:z['selection_time_mae_min']);assert best['epoch']==fit['selected_settings']['epochs']
 assert fit['actual_passes']==q[-1]['epoch']+c['refit'][-1]['epoch'] and fit['optimizer_updates']==q[-1]['optimizer_updates']+c['refit'][-1]['optimizer_updates']
 assert set(rep['cold'])=={'selected','selection_terminal','refit','refit_terminal'}
 for label,v in rep['cold'].items():
  assert v['same_order_same_cold_exact'] and v['same_order_fresh_cold_exact'] and v['row_reorder_maxabs']<=v['row_reorder_atol']
  rs=list((d/(label+'_COLD_ATTEMPTS')).glob('*/RECEIPT.json'));assert len(rs)==1
  for p in rs:
   v=read(p);assert v['model_sha256']==sha(d/(label+'.pt')) and v['input_sha256']==sha(d/(label+'_INPUT.npz')) and v['output_sha256']==sha(p.parent/'FRESH.npy') and v['new_fit_calls']==0 and v['target_free']
   assert v['identity']['helper_sha256']==sha(H/'run.py') and v['identity']['source_sha256']==sha(H.parent/'source.py')
   receipts+=1;bindings[str(p.relative_to(R)).replace('\\','/')]=sha(p)
 probes={s:read(d/(s+'_FIXED_PROBE.json')) for s in ('selection','refit')}
 assert all(v['training_detach_flag_serving_toggle']['max_abs_min']==0 for sp in probes.values() for v in sp.values())
 arms[a]=dict(selected_epoch=best['epoch'],selection_epochs=q[-1]['epoch'],refit_epochs=c['refit'][-1]['epoch'],actual_passes=fit['actual_passes'],optimizer_updates=fit['optimizer_updates'],parent_inner_mae_min=q[0]['selection_time_mae_min'],selected_inner_mae_min=best['selection_time_mae_min'],change_vs_parent_min=best['selection_time_mae_min']-q[0]['selection_time_mae_min'],fit_at_selected_min=best['fit_time_mae_min'],terminal_fit_min=q[-1]['fit_time_mae_min'],terminal_inner_min=q[-1]['selection_time_mae_min'],own_refit_fit_initial_min=c['refit'][0]['fit_time_mae_min'],own_refit_fit_terminal_min=c['refit'][-1]['fit_time_mae_min'],gradient_routes=routes,fixed_probes=probes,cold=rep['cold'],fit_seconds=fr['seconds'],peak_fit_rss_gib=fr['peak_rss_gib'],runtime_minimum_free_gib=fr['resources']['minimum_free_gib'],fit_only_exited_before_zero_fit_cold=True)
 curves[a]=c;inits.append(fit['initial_parameter_sha256']);orders.append(fit['permutation_hashes'])
 for n in ('CURVES.json','DIAGNOSTICS.json','FIT_COMPLETE.json','FIT_ONLY_REPORT.json','REPORT.json','selection_FIXED_PROBE.json','refit_FIXED_PROBE.json'):bindings[str((d/n).relative_to(R)).replace('\\','/')]=sha(d/n)
assert len(set(inits))==1 and orders[0][:min(map(len,orders))]==orders[1][:min(map(len,orders))]
control=curves['detached_companion']['selection'];shared=curves['shared_companion']['selection'];prefix=[dict(epoch=x['epoch'],shared_minus_detached_fit_min=y['fit_time_mae_min']-x['fit_time_mae_min'],shared_minus_detached_inner_min=y['selection_time_mae_min']-x['selection_time_mae_min']) for x,y in zip(control,shared)]
old=read(R/'model_dream/frozen_latent_pool_4625761bb856/adapter/PRIVATE/pool_then_decode/CURVES.json');assert curves['detached_companion']==old
v=dict(status='ROOT_REVIEWED_COMPLETE_PHYSICAL_COMPANION_INTERNAL_PAIR_MECHANISM_PROGRESS_NOT_CANDIDATE',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),family='MODEL_DREAM_PHYSICAL_TIME_COMPANION_SHARED_GRADIENT',problem_id='P2',complete_internal_pair=True,actual_fit_calls=4,total_actual_passes=sum(v['actual_passes'] for v in arms.values()),total_optimizer_updates=sum(v['optimizer_updates'] for v in arms.values()),extra_diagnostic_VJPs=sum(s['extra_VJP_count'] for v in arms.values() for s in v['gradient_routes'].values()),actual_fresh_cold_receipts=receipts,zero_fit_cold_finalizations=2,cold_failure_recoveries=0,arms=arms,common_clock_comparison=prefix,selected_shared_minus_detached_mae_min=arms['shared_companion']['selected_inner_mae_min']-arms['detached_companion']['selected_inner_mae_min'],same_initial_parameters_shuffle_prefix=True,detached_curves_exact_prior_pooled_control=True,all_evidence_sha256=bindings,direct_findings=['Actual companion first shared gradient is positive with shared arm and exactly zero in detached control; primary initial gradient zero in both','Shared selected inner4.946070 versus detached4.975587 and matched parent4.989936 minutes; selected clocks26vs5 differ','Common observed prefix contains alternating early outcomes; later shared arm overfits less than detached, with epoch26 shared4.946070 versus detached5.261168','Detached complete curves exactly reproduce prior pooled control; auxiliary is not deployed and serving flag toggle has zero fixed-output effect','Own-refit fit risk decreases only modestly; one repeatedly exposed inner fold does not establish outer or official gain','Four fits persist and exit before sequential zero-fit cold; all8 actual fresh same-order states pass; fit arms serialized by current RAM admission, not falsely called concurrent'],remaining_limits=['All dev reused, no outer target evaluation/official candidate/statistical significance','Joint clip/AdamW and auxiliary objective jointly change shared trajectory; no unique rootcause proof','Fixed label reversal is output reliance, not accuracy; may move own label into unmasked slots','Parent-world baseline/prep/calibration/membership shift remains','Frozen720 cap not reached and no convergence claim'],disposition='MECHANISM_PROGRESS_ELIGIBLE_FOR_MODEL_OWNED_REPLICATION_OR_CAUSAL_DEPTH; no automatic seed/lr/auxweight/clock sweep',candidate_created=False,outer_scored=False,new_official_score=None,policy_reward_emitted=False)
p=R/'reviews/PHYSICAL_COMPANION_ROOT_ENGINEERING_RESULT_REVIEW.json';put(p,v)
lp=R/'model_execution/ENGINEERING_REVIEW_LEDGER.json';ledger=read(lp);ev=dict(event_id='MODEL_PHYSICAL_COMPANION_COMPLETE_INTERNAL_PAIR',family=v['family'],problem_id=v['problem_id'],family_complete=True,complete_internal_pair=True,metric_scope='one_reused_dev0_internal_selection_ownrefit_engineering',root_review_sha256=sha(p),policy_reward_emitted=False,outer_scored=False,time=v['time']);put(lp,[x for x in ledger if x.get('event_id')!=ev['event_id']]+[ev])
print(json.dumps(dict(status=v['status'],fits=4,epochs=v['total_actual_passes'],updates=v['total_optimizer_updates'],VJP=v['extra_diagnostic_VJPs'],fresh=receipts,delta_min=v['selected_shared_minus_detached_mae_min']),ensure_ascii=False))
