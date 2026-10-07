from pathlib import Path
import json,math,hashlib
R=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text('utf-8'))
def finite(v):
 if isinstance(v,dict):return all(finite(x) for x in v.values())
 if isinstance(v,list):return all(finite(x) for x in v)
 return not isinstance(v,float) or math.isfinite(v)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
E=R/'model_dream/frozen_groupsort_cfd12fb922d3/actual_engineering';C=read(E/'COMPACT.json');arms={};co={}
assert C['status']=='ENGINEERING_COMPLETE' and not C['pending']
for arm,rec in C['results'].items():
 P=E/'PRIVATE'/arm;q=read(P/'CURVES.json');r=read(P/'REPORT.json');s=rec['summary'];assert rec['exit_code']==0 and finite(q) and finite(r)
 sel=q['selection'];ref=q['refit'];assert len(sel)==1026 and len(ref)==s['selected_epoch']+1==1
 assert [x['epoch'] for x in sel]==list(range(1026)) and s['selected_epoch']==0 and s['total_optimizer_updates']==1024
 assert s['learned_same_fresh_exact'] and s['fresh_cold_exact'] and s['same_cold_exact'] and sha(P/'FRESH.npy')==sha(P/'EXPECTED.npy')
 manifest=read(P/'MANIFEST.json');assert all(sha(P/name)==h for name,h in manifest.items())
 rows=sel[1:];best=min(rows,key=lambda z:z['selection_time_mae_min'])
 activity=sum(sum(z['projection_weight_motion']) for z in rows)
 if arm=='spectral_projected':assert max(max(z['post_operator_norms']) for z in rows)<=1+1e-10 and activity>0
 else:assert activity==0
 armout=dict(selected_epoch=0,parent_inner_min=s['parent_inner_mae_min'],best_learned_epoch=best['epoch'],best_learned_inner_min=best['selection_time_mae_min'],best_learned_fit_min=best['fit_time_mae_min'],last_fit_min=rows[-1]['fit_time_mae_min'],last_inner_min=rows[-1]['selection_time_mae_min'],initial_learned_fit_min=rows[0]['fit_time_mae_min'],constraint_motion_sum=activity,maximum_operator_product=max(z['operator_product'] for z in rows),last_operator_product=rows[-1]['operator_product'],maximum_fitprobe_encoded_Jacobian=max((z.get('encoded_Jacobian_L2_max',0) for z in rows)),minimum_ram=s['minimum_available_gib'],seconds=s['seconds'],learning_svd_solves=s['learning_operator_SVD_solves'],actual_optimizer_updates=1024,refit_skips_learning_at_parent0=True,curve_sha256=sha(P/'CURVES.json'),report_sha256=sha(P/'REPORT.json'),scope='all selection/refit rows parsed; source/helper read; ownfit and terminal cold exact reported with target-free child',cold_identity_missing_in_original_helper=True)
 arms[arm]=armout;co[arm]=[{k:z.get(k) for k in ('epoch','fit_time_mae_min','selection_time_mae_min','operator_product','encoded_Jacobian_L2_max','fit_floor_count','projection_weight_motion')} for z in rows if z['epoch'] in (1,2,65,129,257,513,769,1025)]
 assert finite(armout)
a=read(E/'PRIVATE/unconstrained/CURVES.json')['selection'];b=read(E/'PRIVATE/spectral_projected/CURVES.json')['selection'];assert a[:2]==b[:2]
matched=[dict(epoch=i,unconstrained_fit_min=a[i]['fit_time_mae_min'],constrained_fit_min=b[i]['fit_time_mae_min'],unconstrained_inner_min=a[i]['selection_time_mae_min'],constrained_inner_min=b[i]['selection_time_mae_min']) for i in (1,65,129,257,513,769,1025)]
write=lambda p,v:p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n','utf-8')
write(R/'reviews/GROUPSORT_ACTUAL_VALIDATED_COMPACT.json',dict(arms=arms,representative_rows=co,matched=matched,total_optimizer_updates=2048,total_worker_learning_calls=4,complete_dev0_internal_pair=True,outer_scored=False))
P=R/'model_dream/frozen_cherry_2cc1982f1267/actual_engineering';r=read(P/'REPORT.json');assert r['status']=='ACTUAL_DEV0_PAIRED_ENGINEERING_PASS_PENDING_ROOT_REVIEW' and r['actual_fit_calls']==4 and r['total_executed_epochs']==640
out={};allq={}
for arm,v in r['arms'].items():
 q=read(P/(arm+'_CURVES.json'));assert finite(q) and len(q['selection'])==161 and len(q['refit'])==161
 assert v['curves_sha256']==sha(P/(arm+'_CURVES.json')) and all(v[k] for k in ('same_cold_bitwise','fresh_cold_bitwise','parent_Time_bitwise_copied','parent_Iron_numerically_unused'))
 for fname,key in [('model.pt','model_sha256'),('selection_model.pt','selection_model_sha256'),('prediction.npy','prediction_sha256')]:assert sha(P/arm/fname)==v[key]
 assert sha(P/arm/'fresh.npy')==sha(P/arm/'prediction.npy') and sha(P/arm/'fresh_selection.npy')==sha(P/arm/'selection_prediction.npy')
 sel=q['selection'];ref=q['refit'];last=sel[-1]
 out[arm]=dict(selected_epoch=v['selected_settings']['epochs'],inner_iron_t=v['selected_metrics']['iron_mae_t'],matched_W07_iron_t=r['selection_W07_metrics']['iron_mae_t'],local_delta_W07=v['internal_gain_vs_W07_score'],last_fit_iron_t=last['fit_iron_mae_t'],last_chain_fit_iron_t=last['chain_fit_iron_mae_t'],refit_fit_iron_t=ref[-1]['fit_iron_mae_t'],cherry_accepted_total=last['cherry_accepted_total'],grow_prune_accepted=last['accepted_topology_steps_total'],curve_sha256=v['curves_sha256'],selected_cold_exact=True,ownrefit_cold_exact=True)
 allq[arm]=q
assert allq['veto_cherry']['selection'][:41]==allq['migrate_cherry']['selection'][:41]
old=read(R/'model_dream/after_cross_target_exchange_feedback/actual_engineering/moving_partition_CURVES.json');old_control=[{k:z[k] for k in orig} for z,orig in zip(allq['veto_cherry']['selection'],old['selection'])];assert old_control==old['selection']
assert sha(P/'veto_cherry/prediction.npy')==sha(R/'model_dream/after_cross_target_exchange_feedback/actual_engineering/moving_partition/prediction.npy')
matched=[dict(epoch=i,control_inner_iron_t=allq['veto_cherry']['selection'][i].get('selection_iron_mae_t'),migration_inner_iron_t=allq['migrate_cherry']['selection'][i].get('selection_iron_mae_t'),control_fit_iron_t=allq['veto_cherry']['selection'][i]['fit_iron_mae_t'],migration_fit_iron_t=allq['migrate_cherry']['selection'][i]['fit_iron_mae_t']) for i in (40,65,80,120,160)]
write(R/'reviews/CHERRY_ACTUAL_VALIDATED_COMPACT.json',dict(arms=out,matched=matched,original_moving_control_curve_and_prediction_exact=True,total_worker_fits=4,total_sweeps=640,outer_scored=False))
# Salvaged selected model only; no missing refit/terminal or incomplete scientific pair fabrication.
S=R/'model_dream/after_corruption_diagnostic_feedback/cold_evidence_recovery';m=read(S/'EVIDENCE_MANIFEST.json');assert all(sha(R/n)==h for n,h in m['evidence_sha256'].items()) and all(not (R/n).exists() for n in m['unavailable_paths'])
c=read(S/'REPORT.json');exit=read(S/'CHILD_EXIT.json');assert c['actual_fits_this_recovery']==0 and not c['paired_complete'] and exit['returncode']==0
assert sha(S/'SELECTED_FRESH.npy')==sha(R/'model_dream/after_corruption_diagnostic_feedback/actual_engineering/PRIVATE/diagonal/selected_EXPECTED.npy')
write(R/'reviews/FUNCTION_TRAIN_COLD_RECOVERY_ROOT_REVIEW.json',dict(status='ROOT_REVIEWED_SELECTED_ZERO_FIT_COLD_RECOVERY_ONLY',old_evidence_hash_bindings_verified=len(m['evidence_sha256']),old_unsaved_evidence_remains_absent=True,new_fits=0,prior_actual_fits=2,selected_fresh_bitwise=True,refit_and_terminal_recovered=False,complete_pair=False,science_negative=False,outer_scored=False,report_sha256=sha(S/'REPORT.json'),helper_sha256=sha(S/'run.py'),child_identity=read(S/'CHILD_COMPLETE.json')['identity']))
print(json.dumps(dict(groupsort=arms,cherry=out,cold_recovery='selected only,0 fits'),indent=2))
