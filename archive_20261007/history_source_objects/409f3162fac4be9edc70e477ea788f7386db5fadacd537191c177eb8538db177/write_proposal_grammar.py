"""Predeclare the finite custom risk, then bind actual old sources and FIT scale."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
P=Path(__file__).resolve().parent;O=P.parent/'representation_recovery_v1'
sys.path.insert(0,str(P))
from association_model import configs
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(n,x):(P/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def main():
    g=configs();old=read(O/'SESSION.json');state=read(O/'STATE.json')
    # Constants are already fixed in source before any official FIT scale read.
    equation=dict(correct='L_c=mean_abs(f_theta(Q_x,S_x,r_S)-r_Q)',wrong='L_w=mean_abs(f_theta(Q_x,S_x,r_pi(S))-r_Q)',
        primary='L_primary=L_c+.01*FIT_feature_reconstruction',ordinary='L_ordinary=L_primary',experimental='L_margin=L_primary+.1*relu(.001+L_c-L_w)',
        active_hinge_gradient='dL=1.1*dL_c-.1*dL_w+.01*dAux',inactive_hinge_gradient='dL=dL_c+.01*dAux',
        constants=dict(beta=.1,margin=.001,margin_units='Normalized Time residual (physicalTime/FITmeanTime)'),
        meaning='Margin asks for0.1% FITmeanTime absolute-error preference for correct over deranged support associations; beta makes wrong-error gradient coefficient one tenth of primary correct-error coefficient before original gradient clipping',
        self_derived=True,primary_paper_exact_objective_not_claimed=True,not_exact_L1_optimizer_or_convergence_proof=True)
    # Directly inspected historical objective bodies, beyond keyword matching.
    homology=[]
    entries=[(P.parent.parent/'evening_dream_20261001'/'joint_row_context_v18'/'joint_row_model.py',58,67,'FIT episode normalized MAE+.05 reconstruction; no paired wrong-association risk'),
        (P.parent.parent/'bold_search_20261002'/'learned_retrieval_v29'/'model.py',198,216,'WholeFIT retrieval normalized MAE+.01 auxiliary; no matched-minus-deranged-label margin'),
        (O/'snapshot'/'recovery_model.py',90,109,'FIT episode primary MAE+.01 reconstruction; no explicit support dependence loss'),
        (O/'snapshot'/'column_runtime.py',107,124,'Known support labels enter both feature and ICL streams as embeddings; no query label slot')]
    for p,a,b,n in entries:
        lines=p.read_text(encoding='utf-8-sig').splitlines();homology.append(dict(path=str(p),source_sha256=sha(p),inspected_lines=[a,b],objective_or_mechanism=n,source_excerpt='\n'.join(lines[a-1:b])))
    control_refs=[];fit_scales=[]
    for fold in ('dev0','dev1','dev2'):
        row=state['jobs']['inner_R_abs0_bypass0_'+fold];out=Path(row['last_result']).parent;r=read(out/'RESULT.json')
        for n,k in [('RESULT.json','last_RESULT_sha256')]:
            if sha(out/n)!=row[k]:raise ValueError('Actual old RESULT hash')
        ref=dict(fold=fold,config=g[0],actual_control_config=r['config'],declared_control='real_completed_residual_support_no_bypass_singleforward_ordinary',source_scope='Actual old source10; no new old-training repeat',max_completed_steps=r['completed_steps'],
            result=str(out/'RESULT.json'),result_sha256=sha(out/'RESULT.json'),prediction=str(out/'prediction.npz'),prediction_sha256=r['prediction_sha256'],curves=str(out/'CURVES.json'),curves_sha256=r['curves_sha256'],
            checkpoint_pkl=str(out/'checkpoint.pkl'),checkpoint_pkl_sha256=r['checkpoint_sha256'],model_pkl=str(out/'model.pkl'),model_pkl_sha256=r['model_sha256'],source_hashes=r['sources'],
            external_best_result=row['best_source_result'],external_best_RESULT_sha256=row['best_source_RESULT_sha256'],external_best_metric=row['best_metric_receipt'],external_best_metric_sha256=row['best_metric_sha256'],
            short_new_twoforward_control_old_singleforward_exact_gate='MODEL_TESTS.json; synthetic4 updates only, not proof of all actual historical optimization trajectories')
        control_refs.append(ref)
        z=np.load(old['plans'][fold]['blind_inner'],allow_pickle=False);unit=float(z['fit_y'][:,1].mean());res=(z['fit_y'][:,1]-z['fit_x'][:,23])/unit
        fit_scales.append(dict(fold=fold,only_FIT_target_scale_read=True,FIT_meanTime=unit,margin_physicalTime=.001*unit,normalized_residual_MAE=float(np.abs(res).mean()),normalized_residual_std=float(res.std()),
            margin_vs_FIT_residual_MAE=.001/float(np.abs(res).mean()),blind_input_sha256=old['plans'][fold]['blind_inner_sha256']))
    grammar=dict(new_configs=[g[1]],all_configs=g,control_refs=control_refs,historical=old['historical_source_refs'],historical_metric_summary=old['historical_same_fold_own_inner_controls'],seed=old['seed'],source_base='representation_recovery_v1/snapshot',
        new_scientific_configs=1,new_training_chains=3,scientific_risk_roles=2,actual_old_completed_ordinary_refs=3,
        matched_episode_roles_and_same_forward_count=True,primary_only_external_correct_branch_reward=True,no_hinge_or_wrong_error_reward=True,
        initial_cold_grace_steps=8192,maximum_steps=32768,fixed_learning_rate=True,no_seed_width_or_margin_sweep=True,outer_or_official_reward=False,original_confirmation_used=False)
    proposal=dict(status='source_and_tests_ready_waiting_controller_protocol_freeze',equation=equation,
        why='Audited recovery main context output and correctly-associated-label effect remained almost constant; independent raw readout fit variation but worsened own-inner. This tests a risk on actual support association without adding output capacity.',
        actual_evidence=dict(final_recovery_review=str(O/'recovery_root_review'/'FINAL_CAUSAL_REVIEW.json'),sha256=sha(O/'recovery_root_review'/'FINAL_CAUSAL_REVIEW.json'),
            no_predictive_context_gain_claimed=True),
        source_homology_audit=homology,narrow_audit_not_exhaustive_novelty=True,
        FIT_scale_interpretation_after_source_constant_declaration=fit_scales,
        graph='Actual recovery residual-label/no-bypass row_only; same initialization/parameters/AdamW/lr/seed/teacher/data/episode RNG/panel positions',
        pairing='Only three new margin chains queued. Actual old completed ordinary chains are reused, with shared actual checkpoints only at old caps10240/24576/32768. New two-forward ordinary is an engineering equivalence arm, not another research training chain; its wrong forward is diagnostic-only and adds no RNG draw. No equal actual computation/FLOPs claim.',
        derangement='pi is a cyclic rotation1+((step-1)%(supportCount-1)); no support identity fixed points. Duplicate numerical labels may remain numerically equal; actual value-change fraction recorded.',
        label_roles='Only official FIT Time residuals against lawful own-FIT row-excluded OOF teacher. Frozen teacher depends on other FIT labels; this is not end-to-end episode honesty. Real query/outer absent from every teacher/memory.',
        evaluation='Worker has only5key blind packet; inference uses correct associations only. External own-inner metric process opens truth and returns actual correct-branch canonical score/loss for checkpoint selection and conditional step-allocation.',
        ordinary_real_source_control='New two-forward ordinary risk exact old short synthetic trajectory and separate three-actual-FIT two-update gate including gradients/tensors/AdamW/RNG. Actual old complete source10 ordinary trajectories retained without rebind, rewrite or rerun; full old trajectories are not reconstructed by this short gate.',
        game_risks=['Wrong-error increase can satisfy the margin while correct error remains unchanged; explicit tiny example demonstrates this','Loss/gap improvement is not independent evidence of correct prediction gain','Correct and wrong branches share parameters, so increasing wrong error may damage useful memory and correct generalization','Margin objective can have a collapsed stationary point; it is not guaranteed to force context dependence','FIT repeated episodes and upstream OOF residual labels are not independent tasks or a full TabPFN prior'],
        gaming_guard='Store correctMAE/wrongMAE/gap/hinge/support-label movement and actual correct-branch wholeFIT/own-inner separately; wrong MAE/hinge never rank/stop/select candidate. Promotion requires actual matched stronger correct-branch improvement and later independently fixed blind refit.',
        limits=['Repeated development folds/checkpoints and correlated historical views','Conditional rowbootstrap is not training-noise calibration or independent selection confidence','No external data, weights, prior generator, GPUs, RL, paid services, hidden labels or leaderboard reward','No full DreamRSI/RRSI implementation or general algorithm novelty claim'],
        engineering_test_receipt=str(P/'MODEL_TESTS.json'),engineering_not_performance_evidence=True,
        shared_resource=dict(max_local_workers=3,max_global_own_workers=14,CPU_start_lte=92,freeRAM_start_gte_GiB=3,worker_threads=1,priority='BelowNormal',window='Hidden',lock=str(P.parent/'WORKER_START.lock'),
            registry_alias=str(O/'LIVE.json'),old_alias_original_must_be_saved=True,only_recorded_own_PID_created_exe_cmdline_validation=True),
        source_frozen=False,long_training_started=False,outer_truth_read=False,deadline='2026-10-03T11:00:00+08:00',root_review_required_before_training=True)
    write('GRAMMAR.json',grammar);write('PROPOSAL.json',proposal)
    print(json.dumps(dict(grammar_sha256=sha(P/'GRAMMAR.json'),proposal_sha256=sha(P/'PROPOSAL.json'),source_homology_entries=len(homology),old_actual_controls=3,scale=fit_scales),ensure_ascii=False))
if __name__=='__main__':main()
