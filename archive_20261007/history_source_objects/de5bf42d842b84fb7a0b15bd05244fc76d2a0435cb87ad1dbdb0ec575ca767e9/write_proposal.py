"""Bind a new aggregate scientific proposal to actual closed evidence.

Only aggregate JSON/source bytes are read. No rows, labels, weights, SSH or GPU.
This writer is not a training entry point or admission/freeze operation.
"""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

HERE=Path(__file__).resolve().parent
RESEARCH=Path(r'D:\AI+钢铁\research')
TASK=RESEARCH/'gpu_breakthrough_20261003'
OLD=TASK/'model_dream_cycle_v1'

def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def ref(path): return dict(path=str(path),sha256=sha(path))

closed_path=OLD/'reviews/ROOT_MODEL_DREAM_BATCH_CLOSED.json'
closed=read(closed_path)
assert sha(closed_path)=='2c8907b9a1aba8c6570a5fe44b0db268a6fbe5c561a899cd4d19c53ed15c34b1'
assert closed['status']=='complete_saved_audited_root_closed_no_promotion'
assert closed['actual_research_AdamW_updates']==102000
event_path=OLD/'live_runtime_v3/events/000165__structural_source_edit_requested.json'
event=read(event_path)
assert event['event']=='structural_source_edit_requested'

evidence=[]
for c in closed['nine_chain_curve_and_matched_control_comparisons']:
    evidence.append(dict(chain=c['chain'],scope=c['scope'],
        descriptive_best_completed_step=c['descriptive_best_completed_step'],
        best_completed_inner_score=c['best_own_inner_score'],
        minus_actual_sameFIT_cold_T2=c['minus_actual_sameFIT_cold_T2_score'],
        last_step=c['points'][-1]['step'],
        terminal_FIT_minus_inner=c['terminal_FIT_minus_inner'],
        best_time_wmape_minus_actual_sameFIT_cold_T2=c['best_time_wmape_minus_actual_sameFIT_cold_T2']))

homology_sources=[
 (RESEARCH/'bold_search_20261002/oblivious_origin_v15/node_model.py',
  'Already learned entmax selectors + per-depth threshold/scale + product leaf masses + leaf responses, optionally hierarchical. Reject NODE/soft-tree rename.'),
 (RESEARCH/'bold_search_20261002/anova_kernel_v3/model.py',
  'Already elementary-symmetric additive/pair/triple PSD kernels with FIT landmarks and learned covariance. Reject additive ANOVA rename.'),
 (RESEARCH/'overnight_20260929/round37_spline_state.py',
  'Already additive splines and within-physical-group tensor products. Reject spline pairwise rename.'),
 (TASK/'matched_controls_v2/cold_source_capsule/source/canonical/source/work/v20y_final_20260926/core.py',
  'Actual cold T2 ancestry uses SplineMain and pair tensor basis plus tree residual ensembles. These are controls, not new sources.'),
 (RESEARCH/'bold_search_20261002/embedding_origin_v28/embedding_model.py',
  'Joint supervised MAE plus clean feature reconstruction and optional PC latent correction. No marginal feature corruption/label-free InfoNCE stage/frozen head-only phase.'),
 (RESEARCH/'overnight_20260930/denoising_models.py',
  'Gaussian corruption of known FIT target residuals with learned conditional error relaxation. Corrupts target/error state and requires lawful parent; different information and inference path.'),
 (RESEARCH/'overnight_breakthrough_20261003/rank_geometry_recovery_v1/model.py',
  'RNC consumes FIT target distances, uses single-view target-ordered suffix denominators and literal support-label inference. New source has no label input in SSL, clean-corrupt NxN denominator and rowwise learned head.'),
 (RESEARCH/'overnight_breakthrough_20261003/context_association_risk_v1/association_model.py',
  'Correct versus deranged support-label MAE margin risk in labeled episodes; not feature-only corrupted-view instance InfoNCE.'),
 (OLD/'source/model.py',
  'Closed ModernNCA has supervised literal neighbor MAE; Mini has per-member normalized physical MAE. Neither has label-free two-stage frozen representation training.')]
homology=dict(schema='source_formula_homology_review_v1',at_utc=datetime.now(timezone.utc).isoformat(),
  scope='Declared local canonical model sources and explicit SCARF/InfoNCE/contrastive/reconstruction search. Not an exhaustive all-history first-ever proof.',
  sources=[dict(ref(p),formula_review=t) for p,t in homology_sources],
  conclusion='No exact marginal-feature clean-to-corrupt NxN label-free SSL then frozen physical-head homologue found in reviewed sources. Existing contrastive, denoising, embeddings, splines and trees are acknowledged, not erased.',
  external_weights_data_or_training=False)
(HERE/'HOMOLOGY_REVIEW.json').write_text(json.dumps(homology,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

primary=dict(schema='primary_formula_sources_v1',at_utc=datetime.now(timezone.utc).isoformat(),
 author_publication='https://research.google/pubs/scarf-self-supervised-contrastive-learning-using-random-feature-corruption/',
 author_paper='https://arxiv.org/abs/2106.15147',
 author_algorithm_pdf='https://openreview.net/pdf/b63986fb73f0b81b950ec3c4c84a0977ad6bdee1.pdf',
 extraction_method='web primary-author publication and indexed author PDF Algorithm1 text; direct OpenReview fetch encountered browser challenge',
 author_algorithm_verified=dict(q='floor(c*M)',donors='per-feature independent uniform empirical training marginal',
    clean_view_unmodified=True,similarities='cos(g(f(x_i)),g(f(corrupt(x_j)))) / tau, N by N',
    loss='mean_i[-s_ii + logsumexp_j(s_ij) - log(N)]',recommended_c=.6,recommended_tau=1.),
 independent_adaptations=['FIT-only official regression data, never full dataset or query features in SSL',
    'pointwise LayerNorm and dropout0 instead of treating author architecture as reproduced',
    'encoder frozen after fixed endpoint; author original fine-tunes encoder and downstream head',
    'two positive physical targets, abs(error)/FIT target mean then mean both targets',
    'whole original spout category before onehot and lawful fixed canonical 0/1 vocabulary'],
 verified_author_repository=None,
 third_party_implementations_used=False,downloaded_weights_or_dataset=False,
 exact_benchmark_reproduction=False,known_method_not_new_general_algorithm=True)
(HERE/'PRIMARY_SOURCE_REVIEW.json').write_text(json.dumps(primary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

proposal=dict(schema='model_selected_next_mechanism_proposal_v2',at_utc=datetime.now(timezone.utc).isoformat(),
 status='selected_source_primitives_implemented_CPU_gate_pending_no_research_training',
 owner='/root/gpu_next_structure_scout',mechanism='FIT-only marginal-feature contrastive pretraining followed by a frozen representation and small physical MAE head',
 selected_independently_from_measured_history=True,
 class_of_change='Existing SCARF mechanism adapted to a new label-free training-stage graph and frozen-regression representation protocol in this reviewed source scope; not a newly invented architecture or complete Dream-RSI.',
 source_edit_request=ref(event_path),root_scientific_closed_history=ref(closed_path),
 complete_snapshot_root_review=ref(OLD/'reviews/ROOT_LIVE_SNAPSHOT_000166_REVIEW.json'),
 sameFIT_T2_foundation_review=ref(TASK/'matched_controls_v2/ROOT_COLD_T2_FOUNDATION_REVIEW.json'),
 root_SAM_closed_review=ref(RESEARCH/'gpu_next_structure_scout_20261003/cold_sam_recovery_guard_v1/ROOT_FIXED_PAIRED_SAM_REVIEW.json'),
 measured_nine_chain_history=evidence,
 measured_facts=dict(actual_updates=102000,actual_saved_audits=43,Mini_common_2000_mean=closed['Mini_common_completed_2000_score_mean'],
    Mini_common_2000_minus_actual_sameFIT_T2=closed['Mini_common_completed_2000_minus_cold_T2_mean'],
    candidate_scores=None,official_feedback_for_new_recipe=None),
 hypothesis='The closed flexible labeled encoders keep reducing FIT error while inner error does not transfer. A representation constrained to preserve instance information under independent marginal corruption, frozen before labels train only a 66-parameter output head, may prevent label-specific memorization and expose redundant cross-feature structure. This is a testable hypothesis, not evidence that invariance is correct for furnace regression.',
 why_not_more_epochs='Three Mini best completed points are2000; later FIT approaches99+ with persistent inner/T2 deficit. NCA best completed points are500. SAM and energy losses did not close the gap. Fixed SSL information/encoder freeze changes the learning problem.',
 formulas=dict(M=22,q=13,corruption_rate=.6,temperature=1.,
    mask='Uniform size13 subset without replacement independently each row among22 original fields',
    donor='Each selected field independently draws one row index uniformly with replacement from the exact current1468FIT feature bank; self donors legal',
    feature_processing='21 FIT-standardized continuous fields + 2-spout whole-category onehot; constant FIT scale1; no query fitted stats',
    SSL='L=mean_i(logsumexp_j(cos(z_i,ztilde_j))-cos(z_i,ztilde_i))-log(N); clean->corrupt one-way NxN, diagonal identity positive; never2N NT-Xent',
    predictor='h=encoder(FIT-fitted transform(x)); prediction=FIT_unit*exp(clip(linear_32_to_2(h)+FIT_log_median_base,-6,6))',
    supervised='mean_target mean_row abs(physical prediction-physical FIT label)/FIT mean target',
    inference='One row at a time; no learned support labels, online adaptation, batch statistics or label-reconstruction state'),
 architecture=dict(encoder='23->128 LayerNorm ReLU ->128 LayerNorm ReLU ->32 LayerNorm',
    projection='32->64 ReLU->64, discarded at physical prediction',head='32->2,66 trainable weights+bias',
    dropout=0,unlabeled_feature_sources='only current1468FIT',category_values=[0,1],
    encoder_float32=True,preprocessing_and_loss_float64=True),
 paired_controls=[
    dict(arm='scratch_mae',SSL_updates=0,head_updates_primary=6000,encoder_trainable=True,purpose='Same backbone/head from common cold init with ordinary supervised MAE'),
    dict(arm='random_frozen',SSL_updates=0,head_updates_primary=6000,encoder_trainable=False,purpose='Same random representation and head; isolates frozen bottleneck without learned features'),
    dict(arm='identity_ssl_frozen',SSL_updates=6000,head_updates_primary=6000,encoder_trainable=False,purpose='Same NxN contrastive objective and plans/row exposures, clean view both sides; isolates marginal corruption'),
    dict(arm='marginal_ssl_frozen',SSL_updates=6000,head_updates_primary=6000,encoder_trainable=False,purpose='Selected mechanism')],
 paired_limits=['Only identity-versus-marginal SSL arms match total optimizer updates and stage graph. Scratch/random controls have different active capacity or compute; report explicitly.',
    'No denoising-reconstruction matched arm is included, so cannot claim contrastive beats reconstruction.',
    'Prior Mini and exact sameFIT T2 are performance references, not same-backbone causal controls.'],
 data_isolation=dict(scopes=['repeat_f0_inner','repeat_f1_inner','repeat_f2_inner'],FIT_rows_each=1468,query_rows_each=368,
    exact_ordered_IDs_and_features_from_current_frozen_packets=True,
    SSL_stage_no_label_argument_or_query_features=True,head_stage_only_FIT_physical_labels=True,
    query_truth_absent_remote=True,outer_original689_unread=True,
    teacher_required=False,row_excluded_parent_required=False,
    T2_use='Reuse actual samefold saved audited predictions only in local paired scorer; never teacher/input or full2754 deployment weights.',
    full_export_or_outer_scopes='Not admitted by this source protocol; future new fixed scope needs independent root-approved freeze.'),
 budget=dict(cold_chains=12,folds=3,arms=4,fixed_SSL_updates_each_selected_SSL_arm=6000,
    fixed_primary_head_endpoint=6000,head_secondary_descriptive_points=[0,500,2000],
    SSL_early_checkpoint_selection=False,initial_admitted_SSL_updates=36000,initial_admitted_head_updates=72000,
    minimum_total_updates=108000,deep_head_terminal_targets=[12000,20000],
    maximum_if_all12_heads_complete20000=276000,maximum_backward_calls=276000,
    no_epoch_seed_lr_corruption_temperature_sweep=True,GPU_cap=8,CPU_threads_each=2,
    resource_cap_is_not_physical_worker_count=True,wallclock_minutes_estimate=None,
    actual_CUDA_cost_benchmark_before_admission=True),
 continuation_gate=dict(not_implemented=True,after='All12primary heads saved-audited and all local provenance gates pass before truth read',
    rule='At common primary6000, marginalSSL must have positive joint mean delta versus actual T2 AND identitySSL AND random-frozen, no negative fold joint delta versus T2, and neither mean target WMAPE worse versus T2. Otherwise stop this fixed source/protocol under this prospective gate; no failed-parameter rescue or whole-method failure claim.',
    if_pass='Independent model policy may admit next same-budget matched quartet segment from each actual terminal state, not best checkpoint rewind; preserve each fixed6000SSL boundary.',
    deep_endpoints='12000 and20000 are retained prospective terminal scientific points; do not silently replace the original6000primary with inner-best epoch.'),
 recovery_contract=dict(source_freeze_packet_scope_ordered_ID_config_seed_bound=True,
    SSL_and_head_clocks_separate=True,optimizer_moments_group_order_and_step_bound=True,
    Python_NumPy_Torch_CPU_all_CUDA_RNG_and_row_corruption_generators=True,
    stage_transition_only_fixed_SSL_endpoint=True,frozen_all_encoder_parameters_buffers_evalmode=True,
    no_refresh_preprocessing_or_fit_bank_on_resume=True,
    restore_actual_terminal_not_selected_best=True,saved_audit_zero_optimizer_updates=True,
    unknown_identity_fail_closed=True),
 falsifiable_failures=['Marginal corruption may destroy precisely predictive fields/physical relations; lower contrastive loss does not imply regression gain.',
    'Instance negatives may encode nuisance and punish genuinely equivalent events; unique IDs prevent aliases but not semantic duplicates.',
    'Frozen low-capacity head may underfit nonlinear label mapping, or random-frozen can match learned features, falsifying usefulness.',
    'A positive reused-inner result may be adaptive selection optimism, not independent confirmation.',
    'Fixed6000SSL/6000head budgets are administrative prospective endpoints, not sufficient convergence proof. Rising head/FIT curves must retain undertraining uncertainty without changing the frozen selection rule.'],
 anti_overfit_and_confirmation=dict(development_inner_has_been_repeatedly_reused=True,
    no_independent_confirmation_claim=True,not_statistically_significant_without_noise_calibration=True,
    prospective_primary_stage_endpoint_and_fixed_protocol_before_scores=True,
    independent_confirmation='If and only if primary gate passes, freeze recipe/checkpoint rule before one root-held legal independent confirmation split. That future split needs a new FIT-only packet and new T2 rebuild. No outer/original689 is read now.',
    repeated_seed_noise='Not part of exploration or choosing a winning seed; any later fixed replication is separately admitted and reports all seeds.',
    official_diagnostic_feedback='One separate Mini diagnostic scalar can guide broad diagnosis only; never SSL epoch, checkpoint, temperature, corruption rate, mixing, reward or per-row target inference.'),
 implemented=dict(model_primitives=True,stage_engine=True,math_isolation_CPU_gate=False,
    actual1468_packet_engineering_gate=False,CUDA_gate=False,worker=False,controller_integration=False,
    freeze=False,remote_transfer=False,research_training=False,scientific_gain=False),
 primary_sources=ref(HERE/'PRIMARY_SOURCE_REVIEW.json'),homology=ref(HERE/'HOMOLOGY_REVIEW.json'),
 source_files=[ref(HERE/n) for n in ('feature_model.py','stage_engine.py')])
gate=HERE/'CPU_ENGINEERING_GATE.json'
if gate.exists():
    g=read(gate)
    assert g['passed'] and g['sources']=={n:sha(HERE/n) for n in ('feature_model.py','stage_engine.py')}
    proposal['status']='selected_CPU_primitive_gate_passed_no_research_training'
    proposal['implemented']['math_isolation_CPU_gate']=True
    proposal['CPU_engineering_gate']=ref(gate)
(HERE/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json').write_text(json.dumps(proposal,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(proposal=ref(HERE/'MODEL_SELECTED_NEXT_MECHANISM_PROPOSAL.json'),
    status=proposal['status'],research_training=False),ensure_ascii=False))
