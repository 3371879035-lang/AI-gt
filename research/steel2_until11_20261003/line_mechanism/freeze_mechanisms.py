"""Make reviewable frozen dispatch proposals; never launch workers/training."""
import hashlib
import json
from pathlib import Path
from datetime import datetime,timezone

ROOT = Path(__file__).resolve().parent
SOURCE_NAMES = ['attention_equilibrium_pc.py','paired_local_affine.py',
                'mechanism_core.py','model_common.py']


def main():
    tests = json.loads((ROOT/'TEST_REPORT.json').read_text('utf-8'))
    if tests['passed'] != 8 or tests['errors'] or tests['failures']:
        raise RuntimeError('Mechanism tests must pass before source freeze')
    source_files = {name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in SOURCE_NAMES}
    source_hash = hashlib.sha256(json.dumps(source_files,sort_keys=True).encode()).hexdigest()
    candidates = [
        dict(experiment_id='MECH_A1_AttentionExactJointPC',family='attention_equilibrium',
            module='attention_equilibrium_pc.py',config=dict(use_joint=True),
            exact_control='MECH_A0_AttentionNoInference',priority=10,
            hypothesis='Exact joint hierarchical observed-error inference is active and generalizes beyond the identical encoder without inference.'),
        dict(experiment_id='MECH_A0_AttentionNoInference',family='attention_equilibrium',
            module='attention_equilibrium_pc.py',config=dict(use_joint=False),
            exact_control='MECH_A1_AttentionExactJointPC',priority=10,
            hypothesis='Identical initial weights, encoder, hierarchy, fit-label energy supervision and budget; only main deployed inference/risk uses feedforward states.'),
        dict(experiment_id='MECH_B1_LocalAffineTrueDifference',family='paired_local_affine',
            module='paired_local_affine.py',config=dict(pair_weight=.25),
            exact_control='MECH_B0_LocalAffinePointRisk',priority=20,
            hypothesis='Real same-nominal fit-local nearest target-difference supervision improves target-specific locally affine regression beyond pointwise WMAPE alone.'),
        dict(experiment_id='MECH_B0_LocalAffinePointRisk',family='paired_local_affine',
            module='paired_local_affine.py',config=dict(pair_weight=0.),
            exact_control='MECH_B1_LocalAffineTrueDifference',priority=20,
            hypothesis='Same deterministic prototype initialization, current-fit ridge start, parameters, pointwise risk and frozen budget; only target-difference supervision removed.')]
    value = dict(created_at=datetime.now(timezone.utc).isoformat(),
        source_directory=str(ROOT), source_files=source_files,source_hash=source_hash,
        candidates=candidates,mechanism_tests=tests,
        provenance=dict(new_sources=['attention_equilibrium_pc.py','paired_local_affine.py','mechanism_core.py'],
            copied_common_source='D:/AI+钢铁2/research/20261002_until22/model_common.py',
            copied_common_source_sha256=source_files['model_common.py'],
            parent_models_not_used=True,previous_sources_read_only=True),
        resources=dict(threads=1,estimated_peak_ram_mb=1100,actual_peak_ram_measured=False,
            desired_pilot_wall_seconds=300,wall_seconds_is_estimate_not_verified=True),
        schedule=dict(initial_dev_folds=['dev0','dev1'],same_seed_across_paired_arms=True,
            control_completed_before_effect_attribution=True,
            confirm_dev2_only_if_mechanism_active_and_promising_vs_matched_W07=True,
            never_choose_epoch_or_inference_variant_on_outer_labels=True,
            no_pilot_or_daemon_launched_by_this_freezer=True),
        retirement=dict(attention_equilibrium='Retire if chosen checkpoint has mean target motion or coupling-cut movement below 1e-5, or both pilots materially worse than exact no-inference control. Energy decrease alone is no predictive evidence.',
            paired_local_affine='Retire target-difference supervision if both pilots worsen pointwise control; retain independent model backbone only if pointwise control itself gives plausible matched-parent evidence. Do not sweep pair weights.'),
        optional_depth_arm=dict(experiment_id='MECH_A2_ExactPC_NoClampSupervision',
            module='attention_equilibrium_pc.py',config=dict(use_joint=True,clamped_weight=0.),
            dispatch_condition='Only after A1/A0 separate; isolates necessity of fit-label clamping from free equilibrium WMAPE. Not an automatic queued arm.'),
        evidence_boundary=dict(local_only=True,official_submission_candidate=False,
            scientific_benefit_unmeasured=True,competition_training_started=False,
            synthetic_test_fixture_not_external_training_data=True))
    (ROOT/'FROZEN_PROPOSALS.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n','utf-8')
    mechanism = dict(
        attention=dict(energy='E=.25||h1-a(X)||²+.5||h2-P h1||²+.25||t-C h2||²+.5 sum_j q_j(X)*measurement_weight*(D_j[h1,h2,t]-v_j(X))²',
            free_inference='Solve H(X)s=b(X) exactly with torch.linalg.solve; H=R.T@R+D.T@diag(q*measurement_weight)@D, R block triangular with fixed positive diagonal.',
            target_coupling='Both target coordinates participate in observed-field prediction D and hierarchy C. All h1/h2/targets settle jointly in the solve.',
            clamped_phase='At fit only, fix actual normalized log Iron/Time and solve latent Schur system. Train physical WMAPE plus .025*(E_clamp-E_free). Never clamp query targets.',
            why_different='Old observation_clamped_pc performs nonlinear approximate K-step gradient updates and predicts Time alone. This learns a two-layer hierarchy and observed precision, solves both physical targets to an exact strictly convex equilibrium, and differentiates through that exact deployed solver. Not a K/learning-rate retune.',
            exact_control_limit='A1/A0 isolates presence of joint inference in both deployment and primary risk. It is not solely a test-time inference intervention; same-checkpoint coupling-cut diagnostic gives the narrower causal inference test.',
            novelty_limit='Original finite-dimensional discriminative energy architecture, not faithful full paper learning-rule reproduction. Strict convexity/stationarity alone does not imply better WMAPE.'),
        independent=dict(backbone='Target-specific learned diagonal-distance RBF gates over fit-initialized farthest-point prototypes, spline background plus local affine slopes. Deterministic single prediction, no mixture density.',
            start='Fit-local ridge on encoded current-fit features predicts normalized log targets; no deployment teacher or old trained model. Rebuild on refit.',
            supervision='Pointwise physical WMAPE plus .25 times fit-only same-spout nearest-pair true target difference WMAPE. Pair relation reflects field proximity, not sample chronology.',
            mechanism_control='B1/B0 share architecture, initialization, feature schema, fitted ridge start and budget. Remove only pair difference term. Gradients actually change in executed test.',
            why_different='Old conditional_median_experts uses nonlinear neural experts and Laplace mixture-density/median supervision; old AGOP alternates kernel ridge and gradient outer-product distance matrices. This is independently fitted local-affine regression with explicit real-target difference supervision, not copied residual/GP architecture or named PC.',
            novelty_limit='Pair difference penalty can amplify local label noise and remain inferior to pointwise risk; reject if exact control says so. No evidence of competition benefit yet.'),
        previous_negative_evidence=['FINAL_REPORT.md: no stable Attention/joint-PC matched W07 benefit',
            'REVIEW_23.json E290 attention score energy dev0 delta -1.0778808587',
            'REVIEW_37.json E353 observation joint PC MLP dev0 delta -0.6806362798; latent/target motion was real but no predictive improvement',
            'queue_label_clamped_pc.py: prior direct Attention/MLP and warm label-clamped/free-consistency controls already covered'],
        controller_boundary='These are four frozen hypotheses and explicit controls. Root controller must separately record actual source ancestry, outcome feedback and pruning; this file does not claim full Dream-RSI/RRSI.')
    (ROOT/'MECHANISM_NOTES.json').write_text(json.dumps(mechanism,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(dict(source_hash=source_hash,proposals=len(candidates),tests=tests),ensure_ascii=False))


if __name__=='__main__':
    main()
