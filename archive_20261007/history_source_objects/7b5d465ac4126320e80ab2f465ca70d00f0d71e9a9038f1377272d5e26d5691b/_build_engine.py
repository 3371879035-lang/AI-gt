from pathlib import Path
import shutil,json,hashlib
ROOT=Path(__file__).resolve().parent
OLD=ROOT.parent/'warm_support_risk_v1'
for name in ('common.py','resource_gate.py','inherited_policy.py','INHERITED_HISTORY_POLICY_SELECTION.json'):
    shutil.copyfile(OLD/name,ROOT/name)
t=(OLD/'policy.py').read_text('utf-8')
t=t.replace('warm_support_actual_checkpoint_feedback_v1','crossfit_geometry_actual_checkpoint_feedback_v1').replace('GRACE = 1024','GRACE = 2048').replace('not 1024 <= cap <= 32768','not 2048 <= cap <= 8192').replace('Warm observation','Crossfit observation').replace('warm_risk_transition_observed_at0_64_256_1024','cold_role_encoder_observed_at0_256_1024_2048')
(ROOT/'policy.py').write_text(t,'utf-8')
t=(OLD/'controller.py').read_text('utf-8')
t=t.replace('WARM_POLICY_SELECTION.json','CROSSFIT_POLICY_SELECTION.json').replace("selection['minimum_observation_steps']==1024","selection['minimum_observation_steps']==2048").replace('separately declared warm observation','separately declared cold-role observation').replace('local_limit=6','local_limit=3').replace("registry_schema='warm_support_risk_v1'","registry_schema='crossfit_geometry_transfer_v1'")
t=t.replace("completed_steps=r['completed_steps'],base_RNC_step=r['base_RNC_step'],additional_MAE_steps=r['additional_MAE_steps']","completed_steps=r['completed_steps'],per_encoder_steps=r['per_encoder_steps'],total_encoder_optimizer_updates=r['total_encoder_optimizer_updates']")
t=t.replace("base_RNC_step=r['base_RNC_step'],additional_MAE_steps=r['additional_MAE_steps']","per_encoder_steps=r['per_encoder_steps'],total_encoder_optimizer_updates=r['total_encoder_optimizer_updates'],paired_self_metrics=m['paired_self_metrics']")
t=t.replace('new_experimental_configs=2,actual_new_chains=6,warm_RNC_to_MAE_transition=True','new_experimental_configs=1,actual_logical_chains=3,actual_cold_encoders=6,paired_self_only_diagnostic=True')
t=t.replace("parent_checkpoint_sha256=row.get('checkpoint_sha256')))","parent_checkpoint_sha256=row.get('checkpoint_sha256'),identity=ident,at_utc=datetime.now(timezone.utc).isoformat()))")
(ROOT/'controller.py').write_text(t,'utf-8')
t=(OLD/'external_metric.py').read_text('utf-8')
t=t.replace("require(r.get('prediction_branch')=='literal_lawful_FIT_values' and r.get('FIT_RNC_or_MAE_not_external_reward') is True,'Only literal lawful-FIT decoder earns reward')","require(r.get('prediction_branch')=='fixed_disjoint_role_swap_average' and r.get('self_branch_used_for_reward') is False,'Only fixed disjoint-role swap average earns reward')")
t=t.replace("set(pred.files)=={'prediction','query_ids'}","set(pred.files)=={'prediction','prediction_self','query_ids'}")
t=t.replace("controls=validate_controls(p['controls'],job['fold'],pred['query_ids'])","self_prediction=pred['prediction_self'];require(self_prediction.shape==prediction.shape and np.isfinite(self_prediction).all() and (self_prediction>0).all() and np.array_equal(self_prediction[:,0],blind['query_x'][:,22]),'Fixed self-control shape/oldIron')\n    require(r['per_encoder_steps']==r['completed_steps'] and r['total_encoder_optimizer_updates']==2*r['completed_steps'],'Pair counter consistency')\n    controls=validate_controls(p['controls'],job['fold'],pred['query_ids'])")
t=t.replace("np.savez_compressed(loss_path,query_ids=pred['query_ids'],normalized_loss=loss,strong_normalized_loss=control_losses[strong['kind']])","self_loss=np.abs(y-self_prediction)/y.mean(0)\n    np.savez_compressed(loss_path,query_ids=pred['query_ids'],normalized_loss=loss,self_normalized_loss=self_loss,strong_normalized_loss=control_losses[strong['kind']])")
t=t.replace("prediction_branch='literal_lawful_FIT_values'","prediction_branch='fixed_disjoint_role_swap_average'")
t=t.replace("base_RNC_step=r['base_RNC_step'],additional_MAE_steps=r['additional_MAE_steps'],completed_steps=r['completed_steps'],metrics=metric(y,prediction)","per_encoder_steps=r['per_encoder_steps'],total_encoder_optimizer_updates=r['total_encoder_optimizer_updates'],completed_steps=r['completed_steps'],metrics=metric(y,prediction),paired_self_metrics=metric(y,self_prediction),paired_disjoint_minus_self=paired_band(loss,self_loss),self_branch_used_for_reward=False")
(ROOT/'external_metric.py').write_text(t,'utf-8')
s=json.loads((OLD/'SESSION.json').read_text('utf-8'))
proposal=dict(schema='known_V36_crossfit_role_primitive_to_RNC_literal_value_transfer',source_frozen=False,actual_long_chain_started=False,seed=20261003,
    structural_novelty_claimed=False,old_A_only_encoder_E_estimator_primitive='actual V36, disclosed reused primitive',
    new_scope='cold own-role canonical RNC encoders with fixed disjoint literal role-swap average; self fixed same encoder control',
    cold_roles_no_existing_RNC_weight_inheritance=True,old_encoder_seen_E_forbidden=True,role_stats_units_labels_only_own_role=True,
    odd_remainder='One final label-blind unused ID for odd FIT size; no unequal-size role claim',fixed_swap_average=.5,
    main_external_reward='fixed_disjoint_role_swap_average',self_same_point_paired_diagnostic_only=True,
    full_FIT_old_parent_comparison_confounds=['half labels','half preprocessing statistics','smaller support','two encoder fixed average','odd ID exclusion'],
    rungs=[0,256,1024,2048,4096,8192],minimum_observation_steps=2048,per_encoder_cap=8192,maximum_new_optimizer_calls=49152,logical_chains=3,cold_encoders=6,
    deadline_iso='2026-10-03T03:00:00+00:00',max_workers=3,resource_threads=1,query_truth_worker_absent=True,
    history_selection_sha256=hashlib.sha256((ROOT/'INHERITED_HISTORY_POLICY_SELECTION.json').read_bytes()).hexdigest(),actual_old_history_inputs=99,history_selects_rule_only=True,unknown_new_outcome_not_fabricated=True,
    blind_data_refs={fold:plan['origin_packets']['absolute_time'] for fold,plan in s['plans'].items()},
    metric_truth_refs={fold:dict(path=plan['metric_truth'],sha256=plan['metric_truth_sha256']) for fold,plan in s['plans'].items()},controls=s['historical_source_refs'],
    source_metadata_reference_only=str(OLD/'SESSION.json'),source_metadata_reference_sha256=hashlib.sha256((OLD/'SESSION.json').read_bytes()).hexdigest(),
    historical_warm_models_reused=False,outer_official_original689_reward=False,full_DreamRSI_RRSI_copy_claimed=False)
(ROOT/'PROPOSAL.json').write_text(json.dumps(proposal,ensure_ascii=False,indent=2,allow_nan=False),'utf-8')
