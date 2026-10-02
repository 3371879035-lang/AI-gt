"""Bind audit conclusions to completed source/result graphs; no fitting."""
from pathlib import Path
import json,hashlib
OUT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def bind(p):return dict(path=str(p),sha256=sha(p))

a=read(OUT/'HISTORY_AUDIT.json')
assert not a['binding_issues']
records={v['job_id']:v for v in a['steel2_records']}
contrasts=[]
for fold in ('dev0','dev1','dev2'):
 for arm,control,label in [('E255_TargetSchemaInteractionGP','E256_TargetSchemaAdditiveGPControl','interaction_vs_additive'),
                           ('E266_TimeLaplaceKernelMAP','E262_UncenteredRoughControl','Time_log_MAP_vs_Gaussian'),
                           ('E267_DualLaplaceKernelMAP','E262_UncenteredRoughControl','dual_log_MAP_vs_Gaussian'),
                           ('E269_WarmExpertPhysicalLAD','E268_WarmExpertAdditiveResidualGP','physical_OOF_MAP_vs_Gaussian')]:
  r=records[arm+'__'+fold];b=records[control+'__'+fold]
  jr=read(r['job']['path']);jb=read(b['job']['path'])
  for key in ('dataset_sha256','protocol_sha256','parent_recipe_hash','parent_prediction_sha256','parent_metadata_sha256','seed'):
   assert jr[key]==jb[key],(label,fold,key)
  if label in ('Time_log_MAP_vs_Gaussian','dual_log_MAP_vs_Gaussian'):
   for stage in ('selection','refit'):
    rt=[v['kernel_theta'] for v in r['curve_summary'][stage] if v['kind']=='fit_optimizer_traces']
    bt=[v['kernel_theta'] for v in b['curve_summary'][stage] if v['kind']=='fit_optimizer_traces']
    assert rt==bt,(label,fold,'actual geometry differs')
  contrasts.append(dict(label=label,fold=fold,arm=r['job_id'],control=b['job_id'],
        arm_source_hash=r['source_hash'],control_source_hash=b['source_hash'],
        arm_result=r['result'],control_result=b['result'],
        score_difference=r['metrics']['score']-b['metrics']['score'],
        refit_train_Time_MAE_arm=r['train_metrics']['mae'][1],
        refit_train_Time_MAE_control=b['train_metrics']['mae'][1],
        inner_Time_MAE_arm=r['selection_metrics']['mae'][1],
        inner_Time_MAE_control=b['selection_metrics']['mae'][1],
        outer_Time_MAE_arm=r['metrics']['mae'][1],outer_Time_MAE_control=b['metrics']['mae'][1]))

report=dict(status='STOP_DUPLICATE_ROBUST_OBSERVATION_MECHANISM_NO_SUPPORTED_NEW_CANDIDATE',
 source_and_history_bindings=[bind(OUT/'audit_robust_history.py'),bind(OUT/'finalize_audit.py'),bind(OUT/'HISTORY_AUDIT.json')],
 personally_read_graphs=['interaction_gp.py','interaction_kernel.py','gaussian_models.py','centered_gp.py',
   'fit_centered_kernel.py','laplace_kernel.py','expert_residual_gp.py','expert_kernel.py',
   'kernel_residual.py','orthogonal_residual.py','center_scale_residual.py','rational_equation.py',
   'agop_feature_machine.py','pressure_lad_child.py','conditional_laplace_boost.py',
   'robust_kernel_model.py (steel1)'],
 completed_bound_records=dict(steel2=a['completed_steel2_records'],steel1=a['completed_steel1_robust_records']),
 binding_issues=[],matched_contrasts=contrasts,
 E255_model_graph=dict(origin='independent direct identity targets; no parent function input',
   mean='Target-specific Ridge(alpha=1) on fit-standardized numeric fields and nominal onehots',
   fields='Iron all21 numerical; Time nine numerical recipe fields plus nominal spout equality kernel',
   covariance='PSD normalized distinct-field RBF products of orders1/2/3; nominal field equality',
   scale='fit target median centering and fit standard deviation scaling',
   optimization='Fit-only Gaussian marginal likelihood, L-BFGS-B45, learned field/order/noise parameters',
   posterior='GaussianProcessRegressor.predict conditional Gaussian posterior mean; linear mean fixed first',
   inner_selection='No inner kernel/likelihood hyperparameter search; epochs=1',
   refit='Rebuild mean, fit encoding, target units, covariance, noise on actual refit fit rows only'),
 objective_mismatch=dict(exists=True,
   Gaussian='Gaussian residual NLL/evidence contains .5*r.T*(K+vI)^-1*r plus .5*logdet(K+vI); not physical absolute risk',
   competition='On a fixed target/data partition WMAPE denominator is constant in predictions, so physical L1 is its empirical fit loss. The unrestricted population Bayes action for absolute loss is a conditional median.',
   qualification='Under the assumed symmetric Gaussian conditional model mean and median coincide. Mismatch alone does not prove actual conditional skew/heavy tails, nor that a robust replacement generalizes.',
   MAP_boundary='Regularized RKHS LAD solves a function MAP/penalized risk. It is not an integrated Bayesian posterior predictive median; regularization and retained Gaussian mean/evidence estimation remain distinct assumptions.'),
 actual_completed_coverage=[
  dict(family='E266/E267',mechanism='Actual Laplace-observation RKHS latent MAP; Gaussian fit-only geometry/noise fixed; ADMM200; typed order3 rough Matern32 field products; target_link=log',
       source_hash='fd3fbf52a459ad699c8953b2c4c55e7335bcdddf00a3b3d0d7b4a45197babf47',
       source_file_sha256='c402b114db41aab06a22a97c20d615dfa39cfbc3efadea6077be22344202afc7',
       result='All six Time selection/refit stages converge. All dual stages converge. All reused outer folds worse than exact geometry Gaussian controls; unchanged robust observation recipe already retired.'),
  dict(family='E269 vs E268',mechanism='Gaussian fit-only geometry/noise then physical Time OOF-residual Laplace MAP, frozen13 expert geometry; actual physical units, not log targets',
       source_hash='28410c6e645a7418d0d563e7612193735d5118a6be886c9f4f6fe323a8bba95e',
       source_file_sha256='735a846993aef878c0ed042c91646d165b1bc791f23faddefa304fda96860fba',
       result='MAP-minus-Gaussian score +0.0002009609353/-0.00002225199684/-0.00083528452888; no consistent useful robust benefit; dev1 selection ADMM200 explicitly not converged.',
       metadata_correction='latent_laplace_map helper hardcodes objective_units standardized log-target even for E269. Caller passes normalized physical Time OOF residual; that trace label is inaccurate. No old files modified.'),
  dict(family='S2_C031/C032',mechanism='Fit-only finite Gaussian-RBF landmark dictionary; convex physical OOF residual LAD LP with coefficient L1 penalty. Not full GP covariance prior.'),
  dict(family='S2_C037/C038',mechanism='Completed conditional Student-t residual network versus physical-LAD network control; no GP. Freeze/result bindings are in102-record audit.'),
  dict(family='E286/E287/E288/E289',mechanism='Completed degree2 direct/residual rational and fixed-denominator polynomial LAD with sparsity, not Gaussian kernel prior.'),
  dict(family='pressure_lad_child',mechanism='Already-read fit-only fixed spline/pair surface, smooth physical-LAD IRLS with coefficient roughness penalty. Not order3 GP/Laplace likelihood; not treated as a new line here.'),
  dict(family='steel1 K_student/K_time_only',mechanism='Actual completed low-rank functional kernel Student-t profile/MAP IRLS5 with learned coupling; log coordinates; current old frozen-source bytes match job/result hashes.',
       result='Read-only reference only; different origins/protocols are not pooled as replication. Implemented wmape_decode branch has no matching completed job/result found in this bounded audit, so it is not called trained.')],
 uncovered_precise_cell=dict(
   description='No actual completed exact E255 uncentered typed order3 RBF identity-target independent function with a matched Gaussian-control versus exact raw physical-L1 MAP intervention was found in the audited graphs.',
   not_novelty_proof='This is an exact cross-product cell gap, not proof the robust observation mechanism is new. Raw physical kernel LAD and order3 log kernel MAP are already actually covered separately.',
   why_no_model='Historical evidence shows strong interaction-versus-additive gains but not a useful robust-versus-Gaussian effect. Changing an already-tested MAP loss into the exact E255 cell would chiefly combine existing mechanisms. This bounded audit does not provide an additional root-cause observation or fit-contained diagnostic that supports committing another candidate. Do not invent a replacement to keep the line open.'),
 interaction_evidence_limits='E255 versus E256 changes order capacity and its learned hyperparameters simultaneously. The observed fit/inner/outer gains cannot causally separate capacity from cross-field interactions. E255 still loses matched W07 on all3 outer folds; no noise floor or general kernel impossibility claim.',
 next_model=None,alternative_structural_proposal=None,candidate_source_ready=False,
 candidate_tests_passed=False,model_worker_smoke=False,cold_load_tested=False,
 formal_training_started=False,frozen_or_queued=False,
 scope=dict(new_writes=str(OUT),threads=1,data_labels_read=False,large_weights_read=False,
   query_labels_in_fit=False,official_receipts_used=False,external_data_or_weights=False,
   foreign_process_or_git_operations=False,extra_paid_API=False,GPU=False,RL=False))
(OUT/'ROBUST_STOP_REVIEW.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False)+'\n','utf-8')
print(json.dumps(dict(status=report['status'],records=report['completed_bound_records'],contrasts=len(contrasts),tests='12 matched metadata contrasts and12 exact covariance-parameter arm-stage pairs; audit assertions passed',report_sha256=sha(OUT/'ROBUST_STOP_REVIEW.json')),ensure_ascii=False))
