"""Bind read-only historical coverage and current honest negative diagnostic."""
import pathlib,json,hashlib
import diagnose_conditional_signal as d
OLD=d.ROOT.parent/'20261002_until22';OUT=d.OUT

def bind(p):return dict(path=str(p),sha256=d.sha(p))
history=[]
for name,coverage in [
 ('REVIEW_08.json','Conditional residual histogram/CDF median on field Attention and MLP; marginal correlation diagnostic, no proof of nonlinear absence.'),
 ('REVIEW_17.json','Raw/warm additive RBF residual covariance and same-covariance physical LAD; fit/generalization gap.'),
 ('REVIEW_18.json','Input-dependent location and scale via Laplace CART natural gradient with fixed-scale/Euclidean and direct/residual controls; trained, no robust benefit.'),
 ('REVIEW_19.json','Honest structure/estimation split locally affine physical LAD leaves; constant/reused-label/direct/residual controls.'),
 ('REVIEW_20.json','Raw/warm global empirical-Bayes residual covariance; fitted amplitude collapsed, not all nonlinear absence.'),
 ('REVIEW_21.json','Whole raw field conditional CDF tree regions, actual mixture median vs SAME partition mean and residual origin; trained, residual selects zero.')]:
    rp=OLD/name;r=d.read(rp);entries=[]
    for observed in r['observed']:
        jid=observed['job_id'];resultp=OLD/'results'/f'{jid}.json';jobp=OLD/'jobs'/f'{jid}.json'
        result=d.read(resultp);job=d.read(jobp)
        assert result['status']=='completed' and result['source_hash']==job['source_hash']
        assert not result['outer_labels_used_for_selection'] and not result['official_scores_used_for_fit_calibration_or_reward']
        if 'result_sha256' in observed:assert d.sha(resultp)==observed['result_sha256']
        sources=[]
        for filename,expected in job['source_files'].items():
            p=pathlib.Path(job['source_directory'])/filename
            assert d.sha(p)==expected;sources.append(bind(p))
        curve=pathlib.Path(result['curves_path'])
        if 'curves_sha256' in observed:assert d.sha(curve)==observed['curves_sha256']
        entries.append(dict(job_id=jid,result=bind(resultp),job=bind(jobp),curves=bind(curve),
          source_hash=result['source_hash'],sources=sources,status=result['status']))
    history.append(dict(review=bind(rp),coverage=coverage,verified_results=entries,
       findings=r.get('findings',r.get('diagnosis')),historical_partition_not_a_new_confirmatory_test=True))

report=d.read(OUT/'FIT_CONTAINED_SIGNAL_DIAGNOSTIC.json');tests=d.read(OUT/'BOUNDARY_TEST_REPORT.json');assert tests['status']=='PASS'
folds=[]
for f in report['folds']:
    train=[]
    for q in f['cv_traces']:
        train.append([q['fit_mae'][k] for k in ('constant','linear','nonlinear')])
    import numpy as np
    folds.append(dict(fold=f['fold'],baseline_MAE=f['baseline_MAE'],evaluation=f['evaluation'],
      unweighted_CV_train_MAE=dict(zip(('constant','linear','nonlinear'),np.mean(train,axis=0).tolist())),
      nonlinear_against_controls=f['nonlinear_against_controls'],sign_AUC=f['sign_AUC'],conditional_absolute_error=f['conditional_absolute_error']))

final=dict(status='STOP_NO_VALIDATED_NEW_STRUCTURAL_PROPOSAL',diagnostic=bind(OUT/'FIT_CONTAINED_SIGNAL_DIAGNOSTIC.json'),
 boundary_tests=bind(OUT/'BOUNDARY_TEST_REPORT.json'),source_files=[bind(OUT/n) for n in ('diagnose_conditional_signal.py','test_diagnostic_boundaries.py','package_review.py')],
 resource_check=dict(observed_before_run_free_GB=10.46,total_GB=31.61,python=r'D:\python\python.exe -X utf8 -B',CPU_threads=1,diagnostic_seconds=report['seconds'],no_queue_or_daemon_started=True),
 history=history,feature_formula_audited=[bind(d.ROOT/'line_history/history_models.py'),bind(OLD/'model_common.py'),bind(d.ROOT/'line_parent_audit/honest_information/paired_branch/paired_decoder.py')],
 current_root_feedback_bindings=[bind(d.ROOT/'reviews'/n) for n in ('B08_B09_ROOT_REVIEW.json','full19_covariance_readout_two_fold.json','B11_PAIRED_BRANCH_ROOT_REVIEW.json')],
 folds=folds,
 actual_diagnostic_graph='For each fixed parent fit F, reserve original excluded H completely. Split H into 3 folds. Fit preprocessing and fixed 64-tree depth3 conditional LAD probe solely on Htrain residuals yTime-parentF(X). Eval on Htest once. H blocks never share probe training labels. SAME learned partition supports median/mean/sign readouts. Fit a separate identical-budget absolute-residual witness to distinguish scale from location.',
 exact_diagnostic_controls=['Unmodified parent (zero correction)','Htrain scalar residual median','Raw-field penalized linear LAD','Same partitions with mean leaf readout','Single predeclared train-label permutation null; no permutation search'],
 scientific_diagnosis=[
  'Fit-active nonlinear residual correction worsens honest held-out MAE in both current-fit sets. The scalar bias and linear witnesses also worsen parent. Nonlinear vs linear improves only dev0, not reproducibly.',
  'Same-partition means outperform average leaf medians in both folds but both fail zero correction; no causal proof that WMAPE/median objective mismatch explains earlier failures. Direct distributional and exact mixture median controls already exist in history.',
  'Residual-sign AUC below .5 and tiny absolute-error rank association do not establish transferable conditional sign or noise scale. Scale readout fails its scalar control, so no variance-weighted training proposal is licensed.',
  'Historical full hidden and current semantic branch decoder fit descent can coexist with held-out deterioration. The present honest probe adds evidence of weak exploitable low-complexity residual structure; it does not identify sensor noise, latent missing variables, insufficient representation, or teacher self-inclusion as the cause.',
  'Changing a tree/scale/median label would repeat trained mechanisms. No PC, contextual support, rate aux, branch log, larger budget, feature-init, seed or lr child is proposed from this evidence.'],
 claim_limits=report['uncertainty_limits'],
 new_model_source=None,new_worker_smoke=None,next_structural_proposal=None,root_review_required=True,
 only_current_selection_fit_targets_indexed=True,outer_labels_fit_or_memory_or_teacher_or_selection=False,
 official_score_or_receipt_used=False,full_DreamRSI_RRSI_claim=False,row_level_arrays_exported=False)
(OUT/'CONDITIONAL_SIGNAL_REVIEW.json').write_text(json.dumps(final,ensure_ascii=False,indent=2)+'\n','utf-8')
print(json.dumps({'status':final['status'],'bound_historical_results':sum(len(z['verified_results']) for z in history),'folds':folds,'review_sha256':d.sha(OUT/'CONDITIONAL_SIGNAL_REVIEW.json')},ensure_ascii=False))
