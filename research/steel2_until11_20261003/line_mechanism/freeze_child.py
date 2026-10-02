"""Freeze one evidence-grounded child and its matched control; no dispatch."""
import hashlib
import json
from pathlib import Path
from datetime import datetime,timezone

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    tests = json.loads((ROOT/'CHILD_TEST_REPORT.json').read_text('utf-8'))
    if tests['passed']!=5 or tests['errors'] or tests['failures']:
        raise RuntimeError('Child mechanism checks must pass')
    analysis = json.loads((ROOT/'PILOT_CAUSAL_DIAGNOSTICS.json').read_text('utf-8'))
    names = ['target_separable_local_affine.py','paired_local_affine.py','mechanism_core.py','model_common.py']
    files = {name:sha(ROOT/name) for name in names}
    combined = hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()
    child = dict(time=datetime.now(timezone.utc).isoformat(),source_directory=str(ROOT),
        source_files=files,source_hash=combined,
        candidates=[
            dict(experiment_id='MECH_C1_SeparateIronDifferenceTimePoint',
                family='target_separable_local_affine',module='target_separable_local_affine.py',
                config=dict(iron_pair_supervision=True),exact_control='MECH_C0_SeparatePointRisk',
                hypothesis='Fit-only independent target checkpoint selection preserves Iron true-difference supervision while removing Time damage without outer-selected head splicing.'),
            dict(experiment_id='MECH_C0_SeparatePointRisk',
                family='target_separable_local_affine',module='target_separable_local_affine.py',
                config=dict(iron_pair_supervision=False),exact_control='MECH_C1_SeparateIronDifferenceTimePoint',
                hypothesis='Same scalar target optimizers, clipping, independent internal checkpoints, initial weights and budget; remove only Iron neighbor-difference supervision.')],
        code_ancestry=dict(actual_source_parent='paired_local_affine.py',
            actual_source_parent_sha256=files['paired_local_affine.py'],
            experiment_feedback_parents=['MECH_B1_LocalAffineTrueDifference','MECH_B0_LocalAffinePointRisk'],
            comparison_parent='matched legal fold-local W07',
            mechanism_change='Replace globally shared epoch/gradient clipping with independent optimizers, clipping and internal per-target epoch selection. Pair supervision only on Iron; Time remains pointwise supervised. Refit both target epoch budgets on current fit. No outer-label head stitching.'),
        feedback=dict(diagnostics_path=str(ROOT/'PILOT_CAUSAL_DIAGNOSTICS.json'),
            diagnostics_sha256=sha(ROOT/'PILOT_CAUSAL_DIAGNOSTICS.json'),
            comparisons=analysis['matched_comparisons'],
            why_child='Both completed reused pilot folds show Iron benefit but Time damage under global true-difference supervision. Ancestor already had target-specific model parameters; decoupling stopping/optimizer intervention is testable. Absolute models remain far below W07.'),
        resource=dict(threads=1,estimated_ram_mb=1100,pilot_expected_seconds=120,
            actual_child_ram_or_training_time_measured=False),
        schedule=dict(folds=['dev0','dev1'],same_seed_across_pair=True,
            structural_change_not_parameter_seed_sweep=True,
            target_epochs_selected_only_using_internal_target_labels=True,
            selected_settings_epochs_is_max_for_metadata_only=True,
            refit_must_use_selected_settings_target_epochs=True,
            no_training_or_daemon_launched=True),
        tests=tests,
        retirement='Retire if Iron supervision fails to improve separable control in both pilots, or remains strongly below matched W07 without new structural evidence. Do not select mixture/head/epoch using outer labels or scan pair weights.',
        limitations=['Repeated development folds give conditional exploratory evidence, not independent confirmation.',
            'Two independent targets improve training/selection separation but do not guarantee predictive benefit.',
            'Initializers remain original fit-local ridge/farthest-point initializers, not warm/deployment teachers.',
            'Attention exact PC is mechanistically active but currently has no matched-control predictive benefit; no unsupported new Attention child proposed.'])
    (ROOT/'FROZEN_CHILD_PROPOSALS.json').write_text(json.dumps(child,ensure_ascii=False,indent=2)+'\n','utf-8')
    conclusion = dict(time=child['time'],training_started=False,
        paired_comparisons=analysis['matched_comparisons'],
        Attention=dict(finding='Joint equilibrium is active and used; training complete model is inferior to no-inference control on dev1 and nearly tied dev0. Both are substantially worse than W07.',
            selected_checkpoints=[dict(job_id=r['job_id'],mechanism=r['curves']['refit']['chosen_checkpoint'],
                readonly=r['read_only_diagnostics']) for r in analysis['observed'] if 'read_only_diagnostics' in r],
            mechanism_idle=False,predictive_gain_shown=False,
            gradient_conflict_hypothesis='Falsified on first four fit minibatches of each of two stored checkpoints: all encoder target-gradient cosines are positive. Does not establish absence of conflict throughout training.',
            diagnostic_limit='Same-checkpoint removing solve/coupling causes large damage because weights co-adapted to their deployed mechanism. This verifies dependence, not that PC outperforms independently trained feedforward models.',
            child_proposed=False,reason='No evidence-grounded new Attention structure currently justifies more unchanged-architecture runs; keep deeper PC expression budget for independent feature-pressure/history hypotheses.'),
        local_affine=dict(finding='Neighbor-difference supervision reduces Iron WMAPE on both reused development folds, while increasing Time WMAPE on both. Aggregate gains have opposite signs, absolute score about .63/.70 below W07.',
            mechanism_supervision_has_observable_effect=True,
            predictive_gain_over_W07=False,
            child='Independent target optimizers/checkpoints, Iron-only fixed difference supervision, paired independent-point-risk control.'),
        child_freeze_path=str(ROOT/'FROZEN_CHILD_PROPOSALS.json'),child_source_hash=combined)
    (ROOT/'PILOT_CAUSAL_REVIEW.json').write_text(json.dumps(conclusion,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(dict(source_hash=combined,child_arms=2,tests=tests),ensure_ascii=False))


if __name__=='__main__':
    main()
