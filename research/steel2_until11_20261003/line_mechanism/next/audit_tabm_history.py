"""Read-only audit: avoid relabeling an already tested full BatchEnsemble."""
from pathlib import Path
from datetime import datetime,timezone
import json
import hashlib

OLD = Path('D:/AI+钢铁2/research/20261002_until22')
OUT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    pairs = []
    for fold in ('dev0','dev1','dev2'):
        paths = [OLD/'results'/('E201_SharedEnsemble__'+fold+'.json'),
                 OLD/'results'/('E202_SingleMLPControl__'+fold+'.json')]
        ensemble,control = [json.loads(p.read_text('utf-8')) for p in paths]
        pairs.append(dict(fold=fold,ensemble=ensemble['job_id'],control=control['job_id'],
            ensemble_score=ensemble['metrics']['score'],control_score=control['metrics']['score'],
            ensemble_delta_vs_control=ensemble['metrics']['score']-control['metrics']['score'],
            ensemble_delta_vs_W07=ensemble['score_delta_vs_same_local_parent'],
            control_delta_vs_W07=control['score_delta_vs_same_local_parent'],
            ensemble_train_score=ensemble['train_metrics']['score'],
            selected_epochs=[ensemble['selected_settings']['epochs'],control['selected_settings']['epochs']],
            result_sha256=[sha(p) for p in paths]))
    coverage = dict(
        complete_from_scratch_double_target_function=True,
        shared_dense_matrices=True,
        trainable_member_input_output_rank_one_scalings=True,
        independent_member_biases=True,
        independent_member_output_head=True,
        different_first_layer_normal_random_initialization=True,
        later_factors_start_at_one=True,
        fit_only_piecewise_numeric_knots=True,
        nominal_spout_unknown_bucket=True,
        actual_physical_WMAPE_member_gradients=True,
        averaged_member_prediction_served=True,
        epoch_selected_using_internal_mean_prediction_WMAPE=True,
        independent_current_fit_refit=True,
        equal_config_single_member_control=True,
        complete_official_TabM_reproduction=False)
    gaps = dict(
        true_PLR='Historical raw linear + quantile ramp packet is fed straight into the common mixing layer. It lacks a separately learned per-field projection followed by field-local nonlinearity before mixing; that full PLR embedding was not tested.',
        feature_chunk_initialization='Historical first-layer normal factors are sampled per encoded coordinate. Official TabM supports one sampled scalar per raw-field representation chunk; that grouping is absent historically.',
        pooled_risk_gradient='Historical primary loss averages per-member physical WMAPE. Serving/selection use ensemble mean, but ensemble-mean risk is not an additional optimized loss.',
        multihead_control='Historical control has one member, not a many-head common-body ensemble; a precise many-head-only control is absent.',
        statistical_limit='These gaps prevent declaring all TabM variants disproved, but do not justify saying the core BatchEnsemble function was never tried.')
    value = dict(time=datetime.now(timezone.utc).isoformat(),
        files_read={name:sha(OLD/name) for name in ['ensemble_models.py','model_common.py','RESEARCH_PLAN.md',
            'REVIEW_01.json','REVIEW_02.json','REVIEW_03.json','BATCH_40_PROPOSAL.json']},
        historical_source_path=str(OLD/'ensemble_models.py'),
        historical_scope=dict(members=16,width=96,depth=2,n_bins=8,max_epochs=300,
            initial_first_r='normal(0,1)',target_mode='direct',parents_used=False),
        coverage=coverage,uncovered_differences=gaps,matched_results=pairs,
        mean_control_gain=sum(p['ensemble_delta_vs_control'] for p in pairs)/3,
        primary_sources=[
            dict(url='https://github.com/yandex-research/tabm/blob/main/README.md',
                 finding='Author docs describe shared BatchEnsemble, first-layer normal/random-sign factor initialization, feature representation chunks and ensemble prediction. Core matches historical source; grouped numerical embedding implementation differs.'),
            dict(url='https://raw.githubusercontent.com/yandex-research/tabm/main/tabm_reference.py',
                 finding='Official reference source inspected read-only; not installed, executed, or copied as a new architecture.')],
        decision='Do not implement or queue another same-origin TabM/BatchEnsemble core. Prior complete from-scratch BatchEnsemble exists and all three W07 comparisons are negative. New PLR/grouped-init/mean-risk study would need explicit component hypotheses and exact controls, cannot be labeled a previously untried whole architecture.',
        proposals=[],competition_training_started=False,new_model_source_written=False,
        cloud_gpu_attempted=False,existing_sources_modified=False)
    (OUT/'TABM_HISTORY_AUDIT.json').write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n','utf-8')
    print(json.dumps(dict(mean_control_gain=value['mean_control_gain'],pairs=pairs,
        decision=value['decision']),ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
