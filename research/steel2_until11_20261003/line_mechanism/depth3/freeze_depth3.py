"""Freeze an evidence-grounded label-origin/hidden-gradient experiment; no jobs."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import json

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent.parent;OLD=ROOT.parent/'20261002_until22'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def save(p,v):(HERE/p).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n','utf-8')

def main():
    tests=read(HERE/'ENGINEERING_TEST_REPORT.json');smoke=read(HERE/'LIVE_TRAINING_SMOKE.json')
    diagnostic=read(HERE/'FIT_ONLY_DIAGNOSTICS.json');rootreview=read(ROOT/'reviews/B07_RATE_EVIDENCE.json')
    if tests['passed']!=5 or tests['errors'] or tests['failures'] or smoke['status']!='PASS':raise ValueError('Verification incomplete')
    files={p:sha(HERE/p) for p in ('hidden_innovation_supervision.py','sealed_warm_backbone.py','model_common.py')}
    digest=hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    assert digest==smoke['source_hash'];assert files==smoke['source_files']
    observed=[]
    for fold in ('dev0','dev1'):
        r={item['job_id']:item for item in rootreview['results'] if item['job_id'].endswith(fold)}
        base=r['RATE_E0_ClampedRateTimeOnly_'+fold];joint=r['RATE_E1_ClampedRateJoint_'+fold];guard=r['RATE_E2_ClampedRateGuardedJoint_'+fold]
        observed.append(dict(fold=fold,E0_delta=base['delta_vs_matched_W07'],E1_delta=joint['delta_vs_matched_W07'],E2_delta=guard['delta_vs_matched_W07'],
            E1_minus_E0=joint['delta_vs_matched_W07']-base['delta_vs_matched_W07'],
            E2_minus_E1=guard['delta_vs_matched_W07']-joint['delta_vs_matched_W07'],
            E1_selected_Time_epochs=joint['selected_settings']['epochs'],E0_selected_Time_epochs=base['selected_settings']['epochs']))
    history_names=('multiplicative_rate_supervision.py','model_common.py','denoising_training.py','coupled_gp.py',
                   'queue_coupled_gp.py','member_objective.py','label_clamped_pc.py','observation_clamped_pc.py')
    history={str(OLD/p):sha(OLD/p) for p in history_names}
    review=dict(time=datetime.now(timezone.utc).isoformat(),status='EXPLORATORY_PROPOSAL_READY_NO_FORMAL_TRAINING',
        B07_review_path=str(ROOT/'reviews/B07_RATE_EVIDENCE.json'),B07_review_sha256=sha(ROOT/'reviews/B07_RATE_EVIDENCE.json'),
        source_specific_results=observed,fit_only_diagnostics=diagnostic,
        diagnosis=[
            'B07 does not support a stable benefit: E1 improves E0 on dev0, worsens it on dev1 and loses matched W07 on both. E0 dev1 selects Time epoch0, so its small advantage is the existing subset function. Guard loses E1 both folds; no continuation of its recipe.',
            'Rate is actively input-dependent and fit-clamped risk falls to about .0546/.0534. Do not repeat the B05 explanation that a constant rate is solely responsible.',
            'For fixed positive r, |t-T|/meanT + |r*t-I|/meanI equals (|t-T| + a*|t-I/r|)/meanT with a=r*meanT/meanI. Per-row unconstrained minimizer is T for a<1 and I/r for a>1. Shared parameters constrain these individual optima, but approximately half the fit rows have a>1.',
            'The derived I/r pseudolabel has fit MAE 6.989/6.849 seconds, while the original full13 Time function has 4.343/4.532. Roughly 41.1/39.1 percent of pointwise primary/product derivatives oppose. This establishes objective mismatch on legal fit rows even after nuisance learning; it does not estimate a true physical relation or out-of-sample optimum.',
            'Learning r against I/T reuses both fit labels, then freezes that same-fit function while supervising t against I/r. This is legal supervision, not outer leakage, but correlated target noise and estimation error can become a second Time target. No cross-fitted counterfactual was run, so no exclusive causal share can be assigned to same-row reuse.',
            'B07 E0/E1 share the complete median-head backbone. Their comparison isolates supervision boundary rather than proving insufficient representation capacity. B06 changes compression/readout/output together and its separate review cannot prove B07 would be repaired by a larger head.',
            'Fit OOF Iron/Time innovations correlate .3413/.3484; Iron innovation correlates -.3272/-.3348 with original Time(t-y). This is exploratory evidence of a shared unexplained component, not proof it is predictable from inputs or transferable. The new inner auxiliary learnability gate explicitly tests that uncertainty.'],
        history_coverage=dict(inspected_sources=history,searched_roots=[str(OLD),str(ROOT/'line_history')],
            covered=['Ratio ridge initialization plus simultaneous product supervision.',
                'B05 constant-rate warm hidden/product coupling and B07 learned frozen-rate product supervision.',
                'Scratch shared MLP/denoising encoders predicting both legal OOF residual targets.',
                'Shared/private joint GP functions and diagonal/correlated-noise controls.',
                'Warm full-Time body/head joint optimization; warm Time residual hidden readouts.',
                'Exact SPD PC, fit-label clamped PC and actual feature-observation-clamped PC.'],
            uncovered_combination='Complete current-fit13 Time function with original nonlinear median mixture preserved; independent auxiliary signed decoder from actual post-message hidden, predicting legal OOF Iron innovations; frozen-body auxiliary prelearning plus exact detached/joint boundary. No matched source found. Innovation supervision and multitask learning themselves are not novel inventions.',
            PC_new_line=False,reason='No evidence-grounded new observation-inference PC mechanism is being hard-named; keep that opportunity open separately.'),
        proposed_boundary=dict(source=str(HERE/'hidden_innovation_supervision.py'),
            Time='Complete normalized13 expert function; median heads and all bodies/context/message/lift remain trainable. Parent Time is unused. No Time residual output or new common Time decoder.',
            auxiliary='Independent signed 208-to64-to1 decoder of actual post-message projected hidden states. Origin is observed fit Iron minus lawful matching OOF Iron parent. It does not divide by Time or force a derived Time target. Direct-Iron same-architecture arm isolates this label-origin change.',
            stageA='Cache initial frozen-body fit and internal-query hidden only; train auxiliary decoder under physical Iron-origin L1/fit mean Iron. Choose auxiliary epoch0..60 using internal auxiliary labels only, then restore. Body never receives StageA gradients.',
            stageB='Train entire Time function under physical Time L1/fit mean Time, with auxiliary hidden supervision only when StageA beats internal constant epoch0. Independent decoder remains trainable; separate AdamW moments and clipping preserve detached/Time-only causal isolation. Reset fixed torch training RNG after head prelearning so auxiliary stopping cannot perturb Time dropout schedule.',
            scope='Auxiliary is a representation-learning loss only; deployed Iron is exactly W07 parent. Fit innovation error reduction is not deployed Iron accuracy.',
            controls=['innovation_joint vs innovation_detached: identical initial decoder, labels, readiness and capacities; detach only auxiliary hidden gradient.',
                'innovation_detached vs time_only: auxiliary decoder can learn, but entire deployed Time predictions must match bitwise.',
                'direct_Iron_joint vs innovation_joint: same post-message representation and decoder architecture; full Iron versus OOF innovation target, with origin-specific current-fit centering/scaling and internal epoch selection. This is a target-origin intervention, not one-parameter ablation.'],
            retire='If auxiliary is not internally learnable, its gate falls back to Time-only. If joint hidden innovation cannot improve exact detached controls consistently, retire this source family; do not sweep weight/seeds/learning rates. Any reused-fold relative gain remains insufficient for deployment promotion.'),
        engineering=dict(tests=tests,tests_sha256=sha(HERE/'ENGINEERING_TEST_REPORT.json'),
            real_bounded_smoke_path=str(HERE/'LIVE_TRAINING_SMOKE.json'),real_bounded_smoke_sha256=sha(HERE/'LIVE_TRAINING_SMOKE.json'),
            smoke_seconds=smoke['seconds'],smoke_limits=smoke['limits'],cold_load_PASS=True,
            detached_Time_bitwise=True,epoch0_legal=True,
            actual_smoke_gradient_note='At two-epoch refit prelearning, innovation auxiliary/Time body norm=.05043 cosine=.000488, direct Iron norm=6.26696 cosine=-.01748. Only one initial batch and short head fit; these are active-path diagnostics, not predictive benefit or justification to tune weights.'),
        limitations=['OOF auxiliary targets and full-fit query parents have different predictor fitting sets; this inherited innovation dependency is declared.',
            'No proof that shared OOF residual correlation is an input-predictable common function rather than correlated noise.',
            'Retains13, not full19 W07. Architecture-inspired original implementation, not official PC or named-paper reproduction.',
            'Repeated development feedback designed this research intervention; no outer targets enter fitting, readiness, checkpoint selection or calibration.'],
        formal_daemon_started=False,real_training_only_bounded_smoke=True,source_files=files,source_hash=digest)
    save('DIAGNOSIS.json',review)
    candidates=[]
    for code,arm,control,priority in [('F1','innovation_joint','INNOV_F2_DetachedInnovation',0),
            ('F2','innovation_detached','INNOV_F0_TimeOnly',0),('F0','time_only','INNOV_F2_DetachedInnovation',1),
            ('F3','direct_Iron_joint','INNOV_F1_JointInnovation',1)]:
        name={'F1':'JointInnovation','F2':'DetachedInnovation','F0':'TimeOnly','F3':'DirectIronJoint'}[code]
        candidates.append(dict(experiment_id='INNOV_'+code+'_'+name,module='hidden_innovation_supervision.py',
            family='warm_hidden_innovation_supervision',config=dict(arm=arm,required_expert_count=13),
            exact_control=control,dispatch_priority=priority))
    freeze=dict(time=review['time'],source_directory=str(HERE),source_files=files,source_hash=digest,candidates=candidates,
        review_path=str(HERE/'DIAGNOSIS.json'),review_sha256=sha(HERE/'DIAGNOSIS.json'),
        tests=tests,smoke_status='PASS',smoke_sha256=sha(HERE/'LIVE_TRAINING_SMOKE.json'),
        resource=dict(threads=1,estimated_ram_mb=1800,estimated_pilot_seconds=150,
            measured_bounded_four_arm_seconds=smoke['seconds'],full_budget_time_and_peak_not_measured=True),
        schedule=dict(folds=['dev0','dev1'],same_seed_across_arms=True,requires_warm_manifest=True,
            requires_legal_parent_predictions=True,auxiliary_and_Time_epoch0_eligible=True,
            default_epochs=dict(auxiliary_max_epochs=60,max_epochs=40),no_formal_job_or_daemon_launched=True),
        source_ancestry=dict(sealed_B05_body_sha256=files['sealed_warm_backbone.py'],
            feedback_parent='B07 rate learned but objective target mismatch',
            deployment_origin='Complete13 function; unchanged parent Iron'),
        limitations=review['limitations'])
    save('FROZEN_DEPTH3_PROPOSALS.json',freeze)
    print(json.dumps(dict(source_hash=digest,candidates=len(candidates),test_passed=tests['passed'],
        smoke_seconds=smoke['seconds'],formal_training_started=False)))

if __name__=='__main__':main()
