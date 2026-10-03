"""Zero-fit root read of every Fishr curve and all eight fresh cold receipts."""
from pathlib import Path
import json,hashlib,datetime,math
R=Path(__file__).resolve().parents[1];H=R/'model_dream/frozen_fishr_77115b2b12ff/runtime_v2'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
pair=read(H/'PAIR_REPORT.json');assert pair['status']=='COMPLETE_PAIRED_INTERNAL_ENGINEERING'
arms={};curves={};bindings={};receipts=0;initial=[]
for a in ('detached','aligned'):
 d=H/'PRIVATE'/a;c=read(d/'CURVES.json');di=read(d/'DIAGNOSTICS.json');fit=read(d/'FIT_COMPLETE.json');rep=read(d/'REPORT.json');fr=read(d/'FIT_ONLY_REPORT.json')
 assert rep['status']=='COMPLETE_AFTER_ZERO_FIT_COLD_RESUME' and rep['new_fit_calls']==0 and not rep['outer_scored'] and not (d/'FAILURE.json').exists()
 for stage,rows in (('selection',1100),('refit',1376)):
  for rel,h in read(d/(stage+'_PERSISTED.json'))['file_sha256'].items():assert sha(d/rel)==h
  ds=di[stage];qs=c[stage];assert ds['fit_rows']==rows and not ds['query_labels_in_fit'] and not ds['query_features_in_fit'] and ds['Iron_serving_unchanged']
  assert ds['actual_passes']==ds['optimizer_updates']==len(qs)-1 and ds['fullbatch_updates'] and ds['fit_only_supervision']
  assert [q['epoch'] for q in qs]==list(range(len(qs))) and all(math.isfinite(q['fit_time_mae_min']) for q in qs)
  if len(qs)>1:assert ds['domain_counts'] and sum(ds['domain_counts'])==rows and min(ds['domain_counts'])>=16 and all(q['fit_floor_count']==0 and math.isfinite(q['gradient_variance_penalty']) for q in qs[1:])
 q=c['selection'];best=min(q,key=lambda z:z['selection_time_mae_min']);assert fit['selected_settings']['epochs']==best['epoch'] and len(c['refit'])-1==best['epoch']
 assert fit['actual_passes']==fit['optimizer_updates']==len(q)+len(c['refit'])-2 and di['selection']['selection_stale_epochs']==32
 assert set(rep['cold'])=={'selected','selection_terminal','refit','refit_terminal'}
 for label,v in rep['cold'].items():
  assert v['same_order_same_cold_exact'] and v['same_order_fresh_cold_exact'] and v['row_reorder_maxabs']<=v['row_reorder_atol']
  rs=list((d/(label+'_COLD_ATTEMPTS')).glob('*/RECEIPT.json'));assert len(rs)==1
  for p in rs:
   v=read(p);assert v['model_sha256']==sha(d/(label+'.pt')) and v['input_sha256']==sha(d/(label+'_INPUT.npz')) and v['output_sha256']==sha(p.parent/'FRESH.npy') and v['new_fit_calls']==0 and v['target_free']
   assert v['identity']['helper_sha256']==sha(H/'run.py') and v['identity']['source_sha256']==sha(H.parent/'main.py')
   receipts+=1;bindings[str(p.relative_to(R)).replace('\\','/')]=sha(p)
 arms[a]=dict(selected_epoch=best['epoch'],actual_passes=fit['actual_passes'],optimizer_updates=fit['optimizer_updates'],parent_inner_mae_min=q[0]['selection_time_mae_min'],selected_inner_mae_min=best['selection_time_mae_min'],change_vs_parent_min=best['selection_time_mae_min']-q[0]['selection_time_mae_min'],selection_epochs=q[-1]['epoch'],refit_epochs=c['refit'][-1]['epoch'],terminal_fit_min=q[-1]['fit_time_mae_min'],terminal_inner_min=q[-1]['selection_time_mae_min'],terminal_variance_penalty=q[-1]['gradient_variance_penalty'],terminal_head_gradient_variance=q[-1]['gradient_variance_mean'],terminal_hidden_variance=q[-1]['hidden_variance_mean'],terminal_slope_abs_mean=q[-1]['parent_slope_abs_mean'],terminal_body_motion=q[-1]['body_motion'],terminal_head_motion=q[-1]['head_motion'],own_refit_fit_initial_min=c['refit'][0]['fit_time_mae_min'],own_refit_fit_terminal_min=c['refit'][-1]['fit_time_mae_min'],peak_fit_rss_gib=fr['peak_rss_gib'],fit_seconds=fr['seconds'],minimum_free_gib=fr['resources']['minimum_free_gib'],cold=rep['cold'])
 curves[a]=c;initial.append(fit['initial_parameter_sha256'])
 for n in ('CURVES.json','DIAGNOSTICS.json','FIT_COMPLETE.json','FIT_ONLY_REPORT.json','REPORT.json','selection_FIXED_PROBE.json','refit_FIXED_PROBE.json'):bindings[str((d/n).relative_to(R)).replace('\\','/')]=sha(d/n)
assert initial[0]==initial[1] and receipts==8
common=[dict(epoch=x['epoch'],aligned_minus_detached_fit_min=y['fit_time_mae_min']-x['fit_time_mae_min'],aligned_minus_detached_inner_min=y['selection_time_mae_min']-x['selection_time_mae_min'],aligned_variance_penalty=y.get('gradient_variance_penalty'),detached_variance_penalty=x.get('gradient_variance_penalty')) for x,y in zip(curves['detached']['selection'],curves['aligned']['selection'])]
v=dict(status='ROOT_REVIEWED_COMPLETE_FISHR_INTERNAL_PAIR_ALIGNED_STOP_CONTROL_LOCAL_GAIN',time=datetime.datetime.now(datetime.timezone.utc).isoformat(),family='MODEL_DREAM_FIT_SPOUT_READOUT_GRADIENT_VARIANCE_ALIGNMENT',problem_id='P2',complete_internal_pair=True,actual_fit_calls=4,total_actual_passes=sum(x['actual_passes'] for x in arms.values()),total_optimizer_updates=sum(x['optimizer_updates'] for x in arms.values()),actual_fresh_cold_receipts=8,arms=arms,common_clock_comparison=common,all_evidence_sha256=bindings,findings=['Detached normalphysicalL1 selected12 inner4.955342 vsparent4.989936; aligned selectsparent0 and terminal5.073127','Aligned statisticpenalty drops but primaryfit worsens; mechanismactive/not frozen; optimizingvariance objective didnot improve inner','Both bestrelative32stale guards fired; 4calls/88actualupdates, alignedownrefit0 genuine nooptimizer','All8freshcold sameorder exact and reorder declarednumericcompatible; source immutable; actual fit peak~.331GiB, unknown1.4 conservative default serializedtinyfits'],disposition='STOP currentfixedspoutvariancealignment recipe, no lambda/seed/width/smoothing/clock sweep; detached localcontrol eligible for autonomous replication decision, not new candidate',candidate_created=False,outer_scored=False,policy_reward_emitted=False,new_official_score=None)
p=R/'reviews/FISHR_ROOT_ENGINEERING_RESULT_REVIEW.json';put(p,v)
lp=R/'model_execution/ENGINEERING_REVIEW_LEDGER.json';ledger=read(lp);ev=dict(event_id='MODEL_FISHR_COMPLETE_INTERNAL_PAIR',family=v['family'],problem_id='P2',family_complete=True,complete_internal_pair=True,metric_scope='reuseddev0_inner_ownrefit_only',root_review_sha256=sha(p),outer_scored=False,policy_reward_emitted=False,time=v['time']);put(lp,[x for x in ledger if x.get('event_id')!=ev['event_id']]+[ev])
public={k:v[k] for k in ('status','time','family','actual_fit_calls','total_actual_passes','total_optimizer_updates','actual_fresh_cold_receipts','findings','disposition','candidate_created','outer_scored')};public['arms']={a:{k:x[k] for k in x if k!='cold'} for a,x in arms.items()};public['private_root_review_sha256']=sha(p);put(R/'reviews/FISHR_PUBLIC_COMPACT.json',public);print(json.dumps(public,ensure_ascii=False))
