"""Write aggregate independent mechanism proposal; reads no row/prediction arrays."""
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=Path(r'D:\AI+钢铁')
PHASE=ROOT/'research/gpu_breakthrough_20261003/conditional_energy_v2'
CONTROLS=ROOT/'research/gpu_breakthrough_20261003/matched_controls_v2'


def read(path):
    data=Path(path).read_bytes()
    return json.loads(data.decode('utf-8-sig')),hashlib.sha256(data).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path,value):
    if path.exists():raise FileExistsError('Proposal evidence is append-only')
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')


def record(path,reason,lines=None):
    return dict(path=str(path),sha256=sha(path),reason=reason,lines=lines)


def main():
    now=datetime.now(timezone.utc).isoformat()
    freeze,freeze_sha=read(PHASE/'FREEZE.json')
    for name,digest in freeze['source_hashes'].items():
        assert sha(PHASE/'source'/name)==digest
    state,state_sha=read(PHASE/'STATE.json')
    control,control_sha=read(CONTROLS/'ROOT_COLD_T2_FOUNDATION_REVIEW.json')
    assert control['sameFIT_cold_T2_parent_foundation_complete'] and control['actual_source_neural_updates']==33840
    prior,_=read(HERE/'NEXT_STRUCTURE_SCOUT.json')
    math_gate,math_sha=read(HERE/'SAM_PRIMITIVE_CHECKS_v2.json')
    engine_gate,engine_sha=read(HERE/'cold_sam_v1/ENGINEERING_GATE_CPU_v2.json')
    original_gate,original_sha=read(HERE/'cold_sam_v1/ENGINEERING_GATE_CPU.json')
    assert math_gate['passed'] and math_gate['check_count']==14 and engine_gate['passed']
    assert engine_gate['old_component_receipt_sha256']==original_sha
    curves={}
    for name,chain in state['chains'].items():
        points=[]
        for point in chain['points']:
            step=point['step']
            fit=chain['fit_evals'].get(str(step))
            fit_wmape=fit.get('FIT_wmape_by_target') if fit else None
            points.append(dict(step=step,inner_score=point['score'],
                inner_WMAPE_iron=point['wmape_iron'],inner_WMAPE_time=point['wmape_time'],
                FIT_score=100-50*sum(fit_wmape) if fit_wmape is not None else None,
                FIT_WMAPE_by_target=fit_wmape))
        curves[name]=dict(scope=chain['scope'],arm=chain['arm'],completed_update_points=points,
                          declared_terminal=20000,chain_status_at_snapshot=chain['status'])
    actual_t2={r['scope']:dict(FIT_rows=r['FIT_rows'],query_rows=r['query_rows'],score=r['T2_local_score'],
        WMAPE_iron=r['T2_WMAPE_iron'],WMAPE_time=r['T2_WMAPE_time'],
        saved_prediction_sha256=r['saved_prediction_sha256'],fresh_decoder_audit_sha256=r['fresh_process_audit_sha256'],
        source_fit_scope_and_recipe_bound=r['source_fit_scope_and_recipe_bound']) for r in control['rows']}
    direct_evidence=[]
    for fold in range(3):
        path=PHASE/'results'/f'repeat_f{fold}_inner_transformer_mae__to20000'/'RESULT.json'
        result,digest=read(path)
        assert result['completed_steps']==20000 and result['source_hashes']==freeze['source_hashes']
        assert result['query_truth_physically_absent'] and not result['query_truth_accessed']
        direct_evidence.append(dict(path=str(path),sha256=digest,scope=result['scope'],seed=result['seed'],
            completed_steps=20000,packet_sha256=result['packet_sha256'],source_hashes=result['source_hashes'],
            complete_model_optimizer_numpy_sampler_CPU_CUDA_RNG_saved=result['complete_model_optimizer_numpy_sampler_CPU_CUDA_RNG_saved']))
    source_records=[
        record(PHASE/'source/model.py','Actual representation, direct physical loss, shared condition map', '15-83'),
        record(PHASE/'source/engine.py','Actual baseline batch128/AdamW/clip10/complete optimizer+RNG continuation','26-29,238-345,425-449'),
        record(PHASE/'source/primitive.py','Zero-initialized direct head and separate unused strongly convex path','80-107'),
        record(ROOT/'research/bold_search_20261002/neighborhood_origin_v13/risk_model.py','Already-trained warm-T2 SAM; old two_step makes two AdamW updates; helper clip1','17-74,80-129'),
        record(ROOT/'research/bold_search_20261002/neighborhood_origin_v13/REPORT.json','Actual old SAM family completed; negative average local parent delta'),
        record(ROOT/'research/bold_search_20261002/adaptive_origin_v14/adaptive_model.py','Already-existing parameter-scaled ASAM; reject radius/factor rename'),
        record(ROOT/'research/afternoon_dream_20261001/joint_gradient_v7/joint_model.py','Already-existing one-sided conflicting auxiliary-gradient projection on shared trunk','27-31,73-111'),
        record(ROOT/'research/bold_search_20261002/propose_kronecker_gradient_v42.py','Prior explicit PCGrad rename rejection and existing optimizer-geometry inventory','8-16'),
        record(ROOT/'research/bold_search_20261002/oblivious_origin_v15/node_model.py','Already-trained NODE-inspired entmax soft-routing tables; not exact full NODE reproduction'),
        record(ROOT/'research/bold_search_20261002/t2_offset_v4/residual_model.py','Already-existing parent-anchored Gaussian function residual'),
        record(ROOT/'research/bold_search_20261002/retrieval_origin_v29/retrieval_model.py','Already-existing learned-key label/difference-value retrieval'),
        record(ROOT/'research/bold_search_20261002/orthogonal_origin_v9/orthogonal_model.py','Already-existing additive-orthogonalized TT residual/IRLS'),
        record(CONTROLS/'cold_source_capsule/source/canonical/source/work/v20y_final_20260926/v20y_model.py','Actual cold T2 Iron V20Y IMQ/PSpline/CatBoost latent-rate feature structure'),
        record(CONTROLS/'cold_source_capsule/source/canonical/source/product/distribution.py','Actual cold T2 Product per-field nonlinear expert and pair-product channels')]
    evidence=dict(schema='model_selected_next_mechanism_aggregate_evidence_v1',created_at_utc=now,
        mutable_controller_snapshot_path=str(PHASE/'STATE.json'),snapshot_bytes_sha256=state_sha,
        snapshot_is_not_entire_batch_completion_receipt=True,
        frozen_phase_manifest_sha256=freeze_sha,all_five_current_frozen_sources_hash_exact=True,
        completed_direct_20000_receipts=direct_evidence,completed_curve_scalar_snapshots=curves,
        actual_sameFIT_T2=actual_t2,T2_root_review_path=str(CONTROLS/'ROOT_COLD_T2_FOUNDATION_REVIEW.json'),
        T2_root_review_sha256=control_sha,T2_actual_updates=33840,T2_all_three_fresh_saved_decoders_exact=True,
        current_T2_is_parent_foundation_not_W07_or_C063_strong_control=True,
        prior_full_TabM_rejection=prior['homology']['exact_existing_BatchEnsemble'],
        source_records=source_records, row_level_data_or_prediction_values_included=False,
        query_truth_rows_read=False,outer_or_original689_accessed=False)
    evidence_path=HERE/'MODEL_SELECTED_NEXT_MECHANISM_EVIDENCE.json'
    write(evidence_path,evidence)
    subnormal=dict(schema='SAM_pretest_correction_v1',created_at_utc=now,
        original_13_check_receipt=record(HERE/'SAM_PRIMITIVE_CHECKS.json','Retained incomplete pretest coverage; not final mathematical gate'),
        original_source_copy=record(HERE/'sam_primitives_v1_pretest.py','Preserved old subnormal-norm defect source'),
        original_check_copy=record(HERE/'check_sam_primitives_v1_pretest.py','Preserved original13 synthetic checks'),
        defect='For [s,s] at s=2^-1074 the rounded FP64 norm equals s; normalizing by it produces radius sqrt(2)*rho.',
        repair='Normalize in scaled coordinates before reconstructing delta; test analytic [1,1]/sqrt(2) and actual radius.',
        second_repair='Second gradient API rejects non-array inputs with ValueError.',
        final_math_receipt=record(HERE/'SAM_PRIMITIVE_CHECKS_v2.json','14 checks pass; CPU synthetic geometry only'),
        any_real_model_updated_before_math_repair=False,any_frozen_research_source_edited=False,
        final_Torch_gate=record(HERE/'cold_sam_v1/ENGINEERING_GATE_CPU_v2.json','Composite actual-packet CPU engine/resume/decoder/isolation prerequisite'),
        actual_engineering_updates_all_passes=46,actual_backward_calls_all_passes=87,research_training_updates=0)
    write(HERE/'SAM_PRETEST_CORRECTION.json',subnormal)
    proposal=dict(schema='MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL_v1',created_at_utc=now,
        decision=dict(selected_by='Independent proposal model after actual-source/curve review and independent critique',
            mechanism='Fixed-radius cold Transformer SAM with rho0 two-pass one-update paired control',
            mechanism_class='KNOWN_SAM_RISK_INTERVENTION_DEEPENING_NOT_NEW_ARCHITECTURE',
            recommended_now='Finish current finite batch and independent decoder/root audit; prepare one bounded f0 paired diagnostic after new source/worker/CUDA freeze gates.',
            worth_implementing=True,worth_automatic_second_large_GPU_batch=False,
            reason='The direct cold model can reduce FIT error strongly while every20k inner endpoint remains below500. '
                   'Test whether neighborhood risk changes this representation\'s generalization behavior while holding capacity and update count fixed. '
                   'The curves do not identify sharpness as the cause; old warm-expert SAM was negative, so only a small falsifiable transfer test is justified.'),
        constraints=dict(authorized_roots=[str(ROOT),r'C:\Users\huani\Desktop\AI+钢铁云'],
            frozen_sources_or_live_controller_edited=False, new_GPU_training_started=False,
            research_training_updates=0,engineering_updates=46,engineering_backward_calls=87,
            external_weights_data_API_RL_used=False,external_models_or_inference_services_used=False,
            original689_or_outer_truth_accessed=False,query_truth_rows_read=False,
            scores_are='Existing aggregate LOCAL ONLY evidence; no candidate score exists',
            no_full_Dream_RSI_or_RRSI_claim=True),
        evidence=dict(path=str(evidence_path),sha256=sha(evidence_path),state_snapshot_sha256=state_sha,
            actual_T2_review_sha256=control_sha,
            direct_complete20000_inner_minus500={str(f):
                next(p['inner_score'] for p in curves[f'repeat_f{f}_inner_transformer_mae']['completed_update_points'] if p['step']==20000)-
                next(p['inner_score'] for p in curves[f'repeat_f{f}_inner_transformer_mae']['completed_update_points'] if p['step']==500)
                for f in range(3)},
            T2_sameFIT_scores={k:v['score'] for k,v in actual_t2.items()},
            interpretation=['Direct20k inner endpoints:95.10376321975711,95.09843500899788,95.24731407210672; all below500.',
                'FIT-inner separation is observed; local recovery from6000 to20000 does not establish convergence.',
                'All available gap/IFT changes are mixed and remain below early500 at this snapshot; entire batch is still incomplete.',
                'GPU occupancy is a resource fact and supplies no model-quality evidence.',
                'No parameter Hessian spectrum or causal sharpness diagnosis was measured.',
                'Minimum PICNN target Hessian near1 does not imply the complete Hessian equals identity or explain the generalization gap.']),
        representation=dict(model_source_sha256=freeze['source_hashes']['model.py'],
            numeric21_plus_spout1='21 scalar token weights/bias32;2-way spout embedding;CLS plus positional23 tokens',
            trunk='2 TransformerEncoder blocks,width32,heads4,FF64,GELU,norm_first,dropout0;LayerNorm CLS readout',
            output='tanh(condition1(x)) -> tanh(condition2) -> negative zero-initialized2-output linear head',
            direct_registered_parameters=25990,graph_active_parameters=20450,graph_active_tensors=35,
            unused_energy_branch_parameters=5540,unused_tensors=16,
            FIT_objective='mean(abs(exp(tm+ts*z)-exp(tm+ts*y_z))/FIT_mean_physical_targets)',
            T2_comparison='Actual T2 contains V20Y latent-rate/rational/kernel/tree Iron structure and seven fitted Product Time expert lineages with per-field/pair nonlinear channels. '
                            'It is a stronger observed sameFIT parent foundation, with a different model class. Its score does not diagnose the Transformer\'s failure mechanism.'),
        homology=dict(scope='Authorized source inventories and aggregate/actual receipts only; no global novelty claim',
            full_TabM='Rejected exact shared-W rank-one BatchEnsemble already trained in root; cloud mini and structured mini also trained.',
            NODE='Rejected entmax soft-routing table mechanism already in oblivious_origin_v15; not labelled exact full author NODE.',
            teacher_residual_retrieval_orthogonal_tensor='Already trained; no reopening by new labels.',
            PCGrad='Rejected as next new mechanism: joint_gradient_v7 already projects conflicting Iron auxiliary gradients on a shared trunk. '
                   'Symmetric PCGrad would differ in details, but it is the same projection mechanism family, not an independently new structure.',
            SAM=dict(already_trained=True,old_source='neighborhood_origin_v13/risk_model.py',
                old_behavior='Restore seven trained T2 Product experts;Time-only fixed16 macroepochs;rho.05;AdamW lr.0003/wd.003/clip1.',
                old_mean_LOCAL_delta_vs_T2=-0.004933596867014482,
                current_proposed_behavior='Cold raw-dual FeatureCondition representation, both physical targets, originallr.001/wd.0001/clip10;zero-radius same-compute paired control.',
                same_algorithm_family=True,new_structure=False,
                difference_justifies='Only architecture/initialization/risk interaction diagnosis; no SAM novelty or guaranteed gain.',
                cold_SAM_actual_training_receipt_found=False,
                search_scope_caveat='Bounded authorized source text/receipt inventory, not proof of exhaustive historical absence.'),
            ASAM='Already trained warm parameter-scaled variant; not included as a radius/scale retry.'),
        primary_sources=[
            dict(url='https://arxiv.org/html/2010.01412v3',used='Section2,eq2/3 andAlgorithm1:global L2 first-order perturbation,detached second gradient,one update. '
                 'rho.05 is a reported default; it is fixed here without a radius sweep, not a regression guarantee.'),
            dict(url='https://raw.githubusercontent.com/google-research/sam/main/sam_jax/training_utils/flax_training.py',
                 used='dual_vector417-425,get_sam_gradient484-507 andclip/application518-522 confirm normalize,perturb,second gradient,thenclip andone optimizer application.',
                 reproduction='Own PyTorch adaptation; no author model/weights/data/requirements downloaded.'),
            dict(url='https://arxiv.org/abs/2001.06782',used='PCGrad primary source read only to clarify rejected projection-family homology.',candidate_rejected=True)],
        mathematics=dict(neighborhood_objective='min_theta max_{||delta||2<=.05} L_FIT_batch(theta+delta)',
            first='g1=grad_theta L_batch(theta),before clipping,graph-active parameters only',
            perturbation='delta=.05*(g1/scale)/sqrt(sum((g1/scale)^2));zero norm -> zero delta;unused gradients remainNone',
            second='g2=grad L_same_batch(theta+stopgrad(delta));no derivative through delta',
            application='Restore original parameter bytes;clip g2 globalnorm10;one AdamW update on originaltheta;unchanged decoupledweightdecay1e-4',
            rho0_control='Same two forward/backward passes,same batch;discardfirstgrad,consume secondgrad once,delta0',
            explicit_adaptations=['Use current physical-unit MAE rather than author classification loss.',
                'Keep existing decoupled AdamW decay outside perturbation;author JAX loss contains a coupledL2 penalty.',
                'Handle zero/subnormal/nonfinite gradients and all16 unused branch tensors explicitly.',
                'Single model/device batches;no distributed m-sharpness or full original classification code claim.']),
        controls=dict(algorithm_pair=['rho0_doublepass','sam_rho005'],
            same_representation_init_seed_batch_order_loss_units_precision_optimizer_clip_update_count=True,
            current_direct20000='Descriptive completed trajectory only;does not replace the new matched rho0 pair unless a future same-device/source/packet/init/trajectory audit establishes exact reproduction.',
            actual_T2='Reuse the current threefold legally rebuilt cold T2 only as external sameFIT query score/source decoder control;do not load it into SAM training or feature construction.',
            row_excluded_parent_required=False,
            reason_no_parent='The candidate consumes only official FIT features and FIT labels;T2 is never teacher,offset,input,gate ortrainingweight.',
            if_later_teacher_branch='Require separately row-excluded own-FIT T2 predictions for training residual/teacher-derived labels or calibrators;current in-sample parents are not OOF. '
                                  'Never substitute full2754 deploymentteacher or old mismatched1468 weights.',
            currentstrong_control_limit='T2 foundation exists;matching W07/C063 control has not been rebuilt. No strong-history superiority/promotion claim is permitted.'),
        bounded_GPU_protocol=dict(status='PROPOSED_NOT_FROZEN_NOT_LAUNCHED',
            preconditions=['Current bounded batch completed with source/complete-state/saved-decoder audits and root curve review.',
                'New independent research worker/controller must implement current packet/source hashes and no query-label IO.',
                'Actual CUDA model/optimizer/RNG split-resume/rho0 exactness and saved-decoder contracts must pass.',
                'New freeze must bind both methods,all exact packet/currentT2 IDs in order,source,config,budgets andreadout protocol.'],
            FIT_scope='repeat_f0_inner,exact1468FIT/368query from currentbyte-boundpacket7572bc50...;querytargets physicallyabsent',
            seed=263003,batch_size=128,sampler='sameNumPy(seed+2000).choice(1468,128,replace=False) onceperupdate',
            fixed_method_radii=[0.0,.05],steps_per_arm=1000,arm_count=2,
            total_research_optimizer_updates=2000,total_FIT_forward_backward_passes=4000,
            target_exposure='128000 FIT row appearances perarm;not1000 epochs',
            evaluation_updates=[0,500,1000],primary_endpoint=1000,secondary_endpoint=500,
            checkpoint_selection='No best-of-checkpoint win;1000 fixedprimary.500 is preregistered compatibilitydiagnostic,not a source for epoch selection.',
            learning_rate=.001,weight_decay=.0001,gradient_clip=10.,dtype='torch.float64',optimizer='AdamW',foreach=False,fused=False,
            resource='One GPU worker after current batch;threads2,selectedGPUonly,no measuredSAMthroughput/VRAM claimed. '
                     'Do not restart or compete with current GPU workers. Actual update/pass counts govern the cap.',
            continuation='If interrupted,restore complete model,AdamW moments/steps,module modes,NumPy sampler state,CPU andselected-CUDA RNG,protocol/source/data hashes. '
                         'Resume samebackend andmethod;neverweights-onlywarmrestart.',
            real_training_status='No such research updates yet.46CPUengineeringupdates are separate and excluded.'),
        falsification_and_stop=dict(primary='Delta=score(SAM)-score(rho0),at fixed1000 andsamefold;both targetWMAPEs reported without posthoc target weighting.',
            numerical_failure='Stop/failclosed if nonfinite/radius/mask/restore/actualAdamWcount/packet/source/resume/decoder/isolation contract fails;no fallback.',
            reject_fixed_protocol='If Delta1000<=0 or Delta500<0,stopthisfixedprotocol. Mixed/onepoint positive evidence is inconclusive and does not authorize extension.',
            weak_directional_continuation='Only if Delta1000>0 andDelta500>=0 with allgates and fullpairedcurves may a new frozen confirmation run identical f1/f2 pairs1000;no method/seed/radius/width/epoch selection.',
            not_significance='Sign gate is a bounded research decision,not a calibrated effect threshold;independenttrainingnoise is uncalibrated.',
            overfit_handling=['Improved FIT only neverqualifies.',
                'A smaller FIT-inner gap due to worseFIT doesnot count as generalizationgain.',
                'No automatic longer continuation just becauseFITfalls orGPUstaysbusy.',
                'No rho/seed/width/learning-rate rescue sweepafterfailure.',
                'Freeze readouts and expose allpairedresults includingnegative checkpoints,not justwinners.']),
        independent_confirmation_plan=dict(status='CONDITIONAL_FUTURE_PROTOCOL_NOT_EXECUTED',
            before_any_f0_score='Freeze source/graph/rho/seed/budget/checkpoints and direction gate for allfuturefoldpairs.',
            role='Independent evaluator verifies saveddecoder/source/FIT-and-queryIDs before local metric access;proposer sees only frozenprotocol aggregate outcomes.',
            checkpoint='Keep primary1000 fixed acrossfolds;retain0/500/1000 curves;no resetting selectedcheckpoint afterblindreveal.',
            f1_f2_limit='These own-inner splits have been reused and previously examined. This pairedconfirmation is procedural/model-pair independence,not an untouchedholdout.',
            outer_or_original689='No access/experiments in currenttask. A later evaluator-controlled legally row-excluded confirmation would require a separately reviewed exactmatchingFIT T2/control source andunexposedlabel protocol;full2754teacher forbidden.',
            selection_bias='Reusing own-inner repeatedly creates selectionbias;freezing now prevents further within-protocol tuning but cannot erase prior adaptation. '
                           'A new randomsplit of the same historicallyused2754rows cannot be called freshdata.',
            noise='Anyfuturetraining-noise calibration must be preregistered pairedreplication,allrunsreported,not a seedwinnersearch. It doesnot remove adaptivevalidationbias.',
            promotion='Blocked: no qualityresult,sameFIT W07/C063 strongcontrol absent,no freshofficialreceipt,andindependenttrainingnoise notcalibrated.'),
        implemented_checks=dict(synthetic_math=dict(path=str(HERE/'SAM_PRIMITIVE_CHECKS_v2.json'),sha256=math_sha,
                    check_count=14,synthetic_CPU_only=True,model_or_optimizer_updates=0),
            actual_model_engine=dict(path=str(HERE/'cold_sam_v1/ENGINEERING_GATE_CPU_v2.json'),sha256=engine_sha,
                original_model_components_byteexact=True,threecurrentactualFITpackets_verified=True,
                ordinary_vs_rho0_CPU_full_training_state_exact=True,
                two_methods_threefold_complete_split_optimizer_RNG_resume_exact=True,
                sixfreshprocess_saveddecoders_exact=True,unusedbranch_bytes_and_None_state_exact=True,
                query_schema_IDreorder_andcounterfactual_isolation_pass=True,
                engineering_AdamW_updates=46,engineering_backward_calls=87,research_training_updates=0,GPU_used=False),
            CUDAintegration=False,research_worker_controller_transport=False,
            research_source_freeze=False,actual_candidate_training=False,
            mathematical_pretest_correction=record(HERE/'SAM_PRETEST_CORRECTION.json','Original13check coverage preserved;14check repaired gate supersedes it'),
            scope_failure_preserved=record(CONTROLS/'SCOPE_CHECK_FAILED.json','Oldmodel1468scopefail is neverbypassed or rebound')),
        Dream_boundary=dict(real_autonomy='The proposer independently rejected knownhomologies,selected a bounded risk-interaction hypothesis from actual curves,and independentcritic found/fixed a numericalcounterexample.',
            not_claimed=['FullDream-RSI/RRSI system','A newarchitecture','Learnedpolicyuplift','Convergence','Significantgain','Officialscore','Submissioncandidate']),
        files=dict(private_engine_source=str(HERE/'cold_sam_v1/source/sam_engine.py'),
            model_state_examples='cold_sam_v1/private_engineering_states:2engineeringupdates,notresearchcandidates',
            row_level_data_or_prediction_values_in_this_proposal=False),
        memory_used='Historical scope/frozenparent/honestresultboundaries from MEMORY.md147-171;currentclaims independentlyverified above')
    output=HERE/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json'
    write(output,proposal)
    print(json.dumps(dict(proposal=str(output),sha256=sha(output),evidence=str(evidence_path),evidence_sha256=sha(evidence_path),
         candidate_training=False,engineering_updates=46,mathchecks=14),ensure_ascii=False))


if __name__=='__main__':main()
