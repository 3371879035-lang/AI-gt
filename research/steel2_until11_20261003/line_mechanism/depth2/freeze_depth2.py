"""Write read-only causal review and source manifest; never dispatch or train."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent.parent
OLD=ROOT.parent/'20261002_until22'

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def read(path):return json.loads(Path(path).read_text('utf-8-sig'))
def save(name,value):(HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n','utf-8')

def main():
    tests=read(HERE/'ENGINEERING_TEST_REPORT.json')
    if tests['passed']!=5 or tests['errors'] or tests['failures']:raise ValueError('Engineering tests not passed')
    evidence=read(HERE/'GRADIENT_EVIDENCE.json')
    files={p:sha(HERE/p) for p in ('rate_solved_first.py','sealed_warm_backbone.py','model_common.py')}
    combined=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    folds=[]
    for item in evidence['observed']:
        fold=item['fold'];data={}
        for arm in ('D1_JointBodyControl','D2_HiddenMessages','D3_DetachedIronAuxiliary','D4_JointIronSupervision'):
            path=ROOT/'results'/('WARM_'+arm+'_'+fold+'.json');r=read(path)
            data[arm]=dict(score=r['metrics']['score'],epochs=r['selected_settings']['epochs'],
                          result_sha256=sha(path),source_hash=r['source_hash'])
        stats={}
        for stage in ('selection_initial_gradient','refit_initial_gradient','chosen_refit_gradient'):
            g=item[stage];b=g['batches']
            stats[stage]={k:g[k] for k in ('mean_aux_to_Time_norm_ratio','mean_gradient_cosine','negative_cosine_batches','primary_direction_reversed_batches')}
            stats[stage].update(batches=len(b),mean_predicted_rate_std=sum(r['predicted_rate_std'] for r in b)/len(b),
                mean_observed_fit_ratio_std=sum(r['observed_actual_fit_Iron_Time_ratio_std'] for r in b)/len(b),
                mean_auxiliary_Iron_WMAPE=sum(r['auxiliary_product_Iron_WMAPE'] for r in b)/len(b))
        folds.append(dict(fold=fold,metrics=data,
            D2_minus_body=data['D2_HiddenMessages']['score']-data['D1_JointBodyControl']['score'],
            D4_minus_detached=data['D4_JointIronSupervision']['score']-data['D3_DetachedIronAuxiliary']['score'],
            gradients=stats,model_sha256=item['model_sha256']))
    review=dict(time=datetime.now(timezone.utc).isoformat(),status='EVIDENCE_GROUNDED_PROPOSAL_NOT_TRAINED',
        evidence_path=str(HERE/'GRADIENT_EVIDENCE.json'),evidence_sha256=sha(HERE/'GRADIENT_EVIDENCE.json'),
        diagnosis_script_sha256=sha(HERE/'diagnose_auxiliary_gradients.py'),readonly_gradient_seconds=evidence['seconds'],folds=folds,
        causal_interpretation=[
            'Auxiliary product supervision is active and harmful relative to detached controls on both completed reused folds. Detached Time output is reported bitwise identical to message-Time control by root B05 review.',
            'Initial auxiliary physical WMAPE around .16 is 4-5 times primary loss but only approximately 2 times Time-body gradient norm in the four selection-fit minibatches. Loss magnitude alone does not prove gradient domination.',
            'Both initial nuisance rates are exactly constant, despite observed fit ratios varying with standard deviations around .8-.9. At selected refit checkpoints rate standard deviation remains around .03 while observed variation remains around .8-.9.',
            'Selected refit checkpoint auxiliary-versus-Time gradients conflict in all four dev0 minibatches and three of four dev1 minibatches. On dev0 two raw joint gradient vectors point opposite the primary gradient. This does not prove the actual AdamW displacement reversed; moments and coordinate preconditioning were not available in saved checkpoints.',
            'Product auxiliary asks the stronger already-trained Time function to explain Iron using an underlearned nuisance rate. This is consistent with destructive credit assignment. Four batches do not establish an entire-trajectory cause or prove fixed-rate supervision will help.',
            'Auxiliary fit objective reduction is not deployed Iron improvement: Iron remains matching W07 parent. Time-only vs detached isolation is exact; query metrics are evaluation, never fitting inputs.'],
        history_coverage=dict(searched_roots=[str(OLD),str(ROOT/'line_history')],
            inspected_sources={str(OLD/'multiplicative_rate_supervision.py'):sha(OLD/'multiplicative_rate_supervision.py'),
                               str(OLD/'REVIEW_36.json'):sha(OLD/'REVIEW_36.json')},
            already_covered='Fit-observed Iron/Time ridge-initialized independent rate, then simultaneous product-rate/Time training, stop-Time and Time-only controls. Product loses detached -.021693715733/- .062207978599 on dev0/dev1. Merely replacing constant initialization is not a new mechanism.',
            no_matched_source_found='Actual fit Time clamped nuisance-rate prelearning with internal ratio/product checkpoint selection, then permanently frozen input-only rate and separate Time-body product training. Search includes all research Python source, while excluding duplicated snapshot/artifact/result payloads.',
            PC_covered=['exact differentiable SPD joint energy','warm fit-label-clamped residual PC','free response-score energy residuals','feature-observation-clamped joint latent response inference'],
            new_PC_proposed=False,reason='No currently grounded genuine PC proposal survives history audit; preserve future depth budget and do not rename staged supervision as PC.'),
        next_source=dict(path=str(HERE/'rate_solved_first.py'),source_hash=combined,
            mechanism='Stage A learns raw-input-only rate with loss |true fit Time*rate-Iron|/fit mean Iron, no Time model gradient. Rate epoch chosen on internal clamped product error with epoch0 fallback. Stage B freezes this independent nuisance and all rate parameters; complete B05 Time function receives primary plus real Iron-product gradients. Parent Time never used.',
            rate_ready_boundary='Auxiliary eligible only if inner clamped product error beats constant epoch0; frozen refit replays selected rate epoch and readiness. This is a minimal held-out nuisance-learning gate, not a calibration guarantee. Record current-refit fit error and predicted-versus-observed rate dispersion.',
            initial_direction_protection='Guarded arm compares actual proposed AdamW joint displacement to primary-only displacement from identical model and optimizer moments. Joint retained only when dot with current primary gradient <= primary-only and <=0. Otherwise commit primary or no step. This is exact local first-order direction protection, no finite-step primary-risk or score guarantee.',
            exact_controls=['solved_rate_joint vs solved_rate_time_only: identical trained/frozen rate and Time backbone; only product body gradients differ.',
                'solved_rate_guarded_joint vs solved_rate_joint: identical clamped-rate boundary; only actual AdamW displacement guard differs.',
                'constant_rate_joint vs solved_rate_joint: both frozen input-only nuisance; learned clamped-rate function versus constant. Optional secondary control; not a seed/lr sweep.'],
            structure_limits='Same 13 normalized-subset expert backbones, cross-expert hidden messages and original median heads as B05. Not 19 experts, not new common decoder, not a full dual-target deployment, and not predictive coding.',
            falsification='If nuisance remains near constant or cannot improve internal clamped risk, auxiliary falls back to Time-only. If solved joint or guarded joint cannot improve matching Time-only on both reused folds, retire this supervision family without weight/seed sweeps. Even relative improvement cannot become deployment candidate while below W07 or without fresh confirmation.'),
        engineering_tests=tests,tests_sha256=sha(HERE/'ENGINEERING_TEST_REPORT.json'),
        boundaries=dict(competition_training_started=False,daemon_started=False,query_targets_used_for_gradients=False,
                        frozen_B05_sources_modified=False,external_data_or_weights=False,torch_threads=1,diagnostics_fit_batches_only=True))
    save('DIAGNOSIS.json',review)
    candidates=[]
    for code,arm,control in [('E1','solved_rate_joint','RATE_E0_ClampedRateTimeOnly'),
                              ('E0','solved_rate_time_only','RATE_E1_ClampedRateJoint'),
                              ('E2','solved_rate_guarded_joint','RATE_E1_ClampedRateJoint'),
                              ('E3','constant_rate_joint','RATE_E1_ClampedRateJoint')]:
        title={'E0':'ClampedRateTimeOnly','E1':'ClampedRateJoint','E2':'ClampedRateGuardedJoint','E3':'ConstantFrozenRateJoint'}[code]
        candidates.append(dict(experiment_id='RATE_'+code+'_'+title,family='staged_clamped_rate_supervision',
            module='rate_solved_first.py',config=dict(arm=arm,required_expert_count=13),exact_control=control,
            dispatch_priority=0 if code in ('E0','E1') else 1 if code=='E2' else 2))
    freeze=dict(time=review['time'],source_directory=str(HERE),source_files=files,source_hash=combined,candidates=candidates,
        causal_review_path=str(HERE/'DIAGNOSIS.json'),causal_review_sha256=sha(HERE/'DIAGNOSIS.json'),
        resource=dict(threads=1,estimated_ram_mb=1800,pilot_expected_seconds=150,
                      actual_competition_training_resources_measured=False,guard_per_batch_clones_optimizer_moments=True),
        schedule=dict(folds=['dev0','dev1'],same_seed_across_arms=True,requires_warm_manifest=True,
            internal_selection_only=True,rate_and_Time_epoch0_eligible=True,
            epochs_default=dict(rate_max_epochs=60,max_epochs=40),no_training_or_daemon_launched=True),tests=tests,
        limitations=review['next_source']['structure_limits'])
    save('FROZEN_DEPTH2_PROPOSALS.json',freeze)
    print(json.dumps(dict(source_hash=combined,candidates=len(candidates),tests=tests,diagnosis=str(HERE/'DIAGNOSIS.json'))))

if __name__=='__main__':main()
