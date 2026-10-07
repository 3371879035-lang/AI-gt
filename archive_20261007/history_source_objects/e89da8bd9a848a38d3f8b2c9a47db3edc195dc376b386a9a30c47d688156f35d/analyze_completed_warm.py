"""Read-only completed scalar/source/gradient review; no model execution/truth."""
from pathlib import Path
import hashlib,json,math,statistics
BASE=Path(__file__).resolve().parent
TASK=BASE.parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(v,m):
    if not v:raise ValueError(m)
def write(p,v):Path(p).write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
def stats(a):return dict(min=min(a),median=statistics.median(a),max=max(a))
def main():
    session=read(BASE/'SESSION.json');state=read(BASE/'STATE.json');completed=read(BASE/'COMPLETED.json')
    need(state['completed_segments']==completed['completed_segments']==40 and completed['counts']=={'stop':6},'Actual finite terminal40/6')
    need(all(j['status']=='stop' for j in state['jobs'].values()),'No active chain')
    for n,h in session['sources'].items():need(sha(Path(session['snapshot'])/n)==h,'Frozen source unchanged '+n)
    points=[];chains=[];gradients={};private_bindings={}
    for name,j in state['jobs'].items():
        rows=[]
        files=sorted(BASE.glob('results/'+name+'__to*/RESULT.json'),key=lambda p:read(p)['completed_steps'])
        for result_path in files:
            r=read(result_path);metric_path=result_path.parent/'INNER_METRIC.json';m=read(metric_path)
            cpath=result_path.parent/'CURVES.json';curves=read(cpath);c=curves[-1]
            need(r['sources']==session['sources']==m['source_hashes'] and sha(cpath)==r['curves_sha256'],'Actual source/curve binding')
            need(m['worker_RESULT_sha256']==sha(result_path) and m['worker_model_optimizer_not_updated'] and not m['outer_truth_opened'] and not m['original_confirmation_used'] and not m['official_feedback_used'],'Source-bound own-inner receipt only')
            need(c['actual_AdamW_steps']['min']==c['actual_AdamW_steps']['max']==r['base_RNC_step']+r['additional_MAE_steps'],'Actual uninterrupted AdamW counters')
            need(c['query_labels_in_model_or_optimizer'] is False and c['support_labels_enter_output_as_literal_values'],'Actual literal label protocol')
            ctrl=m['strongest_registered_own_inner_control'];d=m['metrics']['score']-ctrl['metrics']['score']
            row=dict(chain=name,fold=r['fold'],support_role=r['config']['support_role'],base_RNC_step=r['base_RNC_step'],additional_MAE_steps=r['additional_MAE_steps'],
                FIT_score=c['training']['score'],own_inner_score=m['metrics']['score'],delta_vs_actual_strong=d,actual_strong_kind=ctrl['kind'],
                FIT_episode_MAE=c['FIT_episode_MAE'],inference_effective_support=c['inference_effective_support'],episode_effective_support=c['effective_support'],
                key_RMS=c['key_RMS'],key_across_support_SD=c['key_across_support_SD'],actual_AdamW_total_updates=c['actual_AdamW_steps']['min'],
                RESULT_sha256=sha(result_path),CURVES_sha256=sha(cpath),INNER_METRIC_sha256=sha(metric_path))
            rows.append(row);points.append(row)
            private_bindings[str(result_path)]=sha(result_path);private_bindings[str(metric_path)]=sha(metric_path);private_bindings[str(cpath)]=sha(cpath)
        need(len(rows)==j['new_points'],'All actual checkpoint rows exactly accounted')
        latest=read(j['last_result']);spath=Path(j['last_result']).parent/'STAGES.json';need(sha(spath)==latest['stage_events_sha256'],'Actual gradient event hash')
        events=read(spath);need(len(events)==j['additional_MAE_steps'],'Latest complete events are actual newupdates only')
        need(all(e['step']==i+1 and e['total_parameter_updates']==j['base_RNC_step']+i+1 and not e['support_gradient_stopped'] and e['support_query_IDs_disjoint'] for i,e in enumerate(events)),'Actual label roles/counters/fullgradient path')
        grad={k:stats([e[k] for e in events]) for k in ('gradient_norm','query_key_gradient_norm','support_key_gradient_norm')}
        need(all(v['min']>0 and math.isfinite(v['max']) for v in grad.values()),'Actual both label-key gradient paths nonzero')
        gradients[name]=[e['query_ID_sha256'] for e in events]
        private_bindings[str(spath)]=sha(spath)
        selected=next(r for r in rows if r['additional_MAE_steps']==j['best_steps'])
        chains.append(dict(chain=name,fold=j['base_job']['fold'],support_role=j['base_job']['config']['support_role'],base_RNC_step=j['base_RNC_step'],
            new_updates=j['additional_MAE_steps'],selected_additional_steps=j['best_steps'],initial=rows[0],selected=selected,endpoint=rows[-1],
            selected_gain_vs_initial=selected['own_inner_score']-rows[0]['own_inner_score'],new_gradient_summary=grad,
            actual_stop_reason=j['last_decision']['reason'],step_cap_is_sufficiency_proof=False))
    matched={}
    for f in ('dev0','dev1','dev2'):
        a,b=gradients['W_sampled96_'+f],gradients['W_all_fit_minus_Q32_'+f];n=min(len(a),len(b));need(a[:n]==b[:n],'Actual overlapping Q32 sameRNG pair')
        matched[f]=dict(actual_matched_prefix_updates=n,query_ID_schedule_exact=True)
    need(len(points)==40 and sum(c['new_updates'] for c in chains)==43008,'40 checkpoints/43008 actualoptimizerupdates')
    facts=[
        dict(fact='label path and training state are active',evidence='All43008 actual events have finite nonzero query/support gradients, source counters increment continuously; point0 preserves real RNC AdamW/RNG and saved inference.',not_proved='This does not prove appropriate geometry, unbiased decoder or generalization.'),
        dict(fact='Full support training fixes support exposure but does not close strong-control deficit',evidence='All3 full-arm selected own-inner scores remain below the samefold registered strongest parent.',not_proved='A/E size and diagonal/noise sufficiency are not calibrated.'),
        dict(fact='dev2 full arm exhibits growing FIT/own-inner separation',evidence='FIT96.686478->97.519194 while own-inner95.351656->95.133333; selected point256.',not_proved='Does not prove all architectures fail solely by overfitting.'),
        dict(fact='dev0/dev1 sampled risk moves encoder away from previously sharp RNC FIT geometry',evidence='FIT falls about.318/.328 and inference ESS32.47/37.83->64.16/72.60; own-inner gains only.00609/.02918.',not_proved='ESS and learned LayerNorm amplitude changes are diagnostics, not causal attribution.'),
        dict(fact='CPU speed is not a demonstrated explanation of this line failure',evidence='43008 real additional updates completed; dev2 full improves FIT while held-out proxy declines.',not_proved='Administrative cap does not establish convergence; GPU may broaden compute but no GPU improvement was measured.')]
    analysis=dict(schema='completed_warm_label_role_gradient_curve_review_v1',scope='read-only source,40 existing full checkpoint curves and43008 existing gradient events; no model inference/optimization/truth packets',
        scientific_root_close_claimed=False,SESSION_sha256=sha(BASE/'SESSION.json'),STATE_sha256=sha(BASE/'STATE.json'),COMPLETED_sha256=sha(BASE/'COMPLETED.json'),source_hashes=session['sources'],
        actual_chains=6,experimental_configs=2,actual_checkpoint_points=40,actual_additional_FIT_updates=43008,points=points,chains=chains,matched_query_schedule=matched,
        facts_and_limits=facts,private_evidence_bindings=private_bindings,no_model_or_optimizer_or_snapshot_change=True,no_new_predictions=True,no_truth_packet_read=True,new_official_score=None,new_candidate_qualified=False)
    write(BASE/'COMPLETED_WARM_MECHANISM_REVIEW.json',analysis)
    historical=[TASK.parent/'bold_search_20261002'/'role_origin_v36'/'role_model.py',TASK.parent/'bold_search_20261002'/'ROLE_ADAPTATION_ORIGIN_PROPOSAL.json',TASK.parent/'bold_search_20261002'/'role_origin_v36'/'REPORT.json',TASK.parent/'bold_search_20261002'/'crossfit_metric_v2'/'rfm_model.py']
    h=[dict(path=str(p),sha256=sha(p)) for p in historical]
    proposal=dict(schema='A_only_RNC_E_literal_response_homology_review_v1',status='proposal_only_no_source_training_freeze_or_newscore',decision='REJECT_AS_NEW_LABEL_ROLE_MECHANISM',
        homology_found=True,historical_sources=h,
        exact_historical_encoder_label_role=dict(phase='role_origin_v36',roles='stable real-ID label-blind split, swap two branches',encoder='A rawtargets only; preprocessing/unit/network trained onlyA',response='same frozen A encoder; selfA vs disjointE response estimation with equal roles',ensemble='fixed swapped-role average'),
        differences_if_used_as_known_transfer=dict(current_encoder='RNC scalar-Time geometry',current_decoder='literal constant-mean with same frozen distance/temp; no fitted ridgehead',historical_encoder='differentiable conditional ridge representation plus auxiliary',historical_decoder='ridge estimated global coefficients',new_algorithm_claim=False),
        recommended_new_GPU_mechanisms=0,reason='Honest geometry/response label-role primitive already trained inV36, not merelyRFM/RuleFit. Warm negative evidence alone does not justify another independent algorithm orGPU rental cause.',
        conditional_known_transfer_only=dict(would_require_root_explicit_choice=True,do_not_reuse_E_label_seen_parent=True,coldA_encoder_frozenA_preprocessing_Aunits=True,
            labelblind_equalA_E_roles=True,Etargets_absent_encoder_normalization_policy=True,equal_size_samegeometry_A_vsE_literal_response=True,swap_fixedmean=True,
            actual_cost_and_strictAdamW_RNG_engineering_required_beforefreeze=True,owninner_only_select_completedpoint_thenfixedblindouter=True,outer_or_original689_orofficial_reward=False),
        limits=['Halving representation FIT may lose signal','Honesty is defined only for encoder/response label roles, not a Wager theorem','Samegeometry A-vsE decoder diagnoses label reuse but does not prove memorization is current cause','No GPU run or score measurement occurred'],
        COMPLETED_WARM_MECHANISM_REVIEW_sha256=sha(BASE/'COMPLETED_WARM_MECHANISM_REVIEW.json'),no_training_or_newdata=True)
    write(BASE/'GPU_MECHANISM_AND_HOMOLOGY_REVIEW.json',proposal)
    print(json.dumps(dict(passed=True,points=len(points),updates=43008,chain_selected=[dict(chain=c['chain'],steps=c['selected_additional_steps'],score=c['selected']['own_inner_score'],delta_strong=c['selected']['delta_vs_actual_strong'],gain_initial=c['selected_gain_vs_initial']) for c in chains],review_sha256=sha(BASE/'COMPLETED_WARM_MECHANISM_REVIEW.json'),proposal_sha256=sha(BASE/'GPU_MECHANISM_AND_HOMOLOGY_REVIEW.json'))))
if __name__=='__main__':main()
