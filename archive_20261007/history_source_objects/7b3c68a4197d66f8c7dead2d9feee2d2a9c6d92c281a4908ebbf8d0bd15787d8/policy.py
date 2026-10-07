"""Source-bound finite allocation from real own-inner checkpoint feedback.

The Gaussian feedback model is an engineering, conditional approximation over
reused development rows. It is not independent-trial Bayesian evidence or RL.
Unknown branches have a prior, never an invented measured score.
"""
import math
import numpy as np

POLICY_VERSION = 'crossfit_geometry_actual_checkpoint_feedback_v1'
RULES = ('static_observed', 'conditional_checkpoint', 'conditional_two_declines')
DEFAULT_RULE = 'conditional_checkpoint'
GRACE = 2048
CAP = 8192
MINIMUM_GAIN = 1e-4
PRIOR_VARIANCE = .01 ** 2


def paired_band(candidate, reference, seed=20261003, replicates=1600):
    candidate = np.asarray(candidate, float)
    reference = np.asarray(reference, float)
    if candidate.shape != reference.shape or candidate.ndim != 2 or candidate.shape[1] != 2 or len(candidate) < 2:
        raise ValueError('Actual same-ID two-target normalized loss arrays required')
    if not np.isfinite(candidate).all() or not np.isfinite(reference).all():
        raise ValueError('Finite checkpoint losses required')
    if int(replicates) < 2:
        raise ValueError('At least two conditional bootstrap replicates required')
    values = 50. * np.sum(reference - candidate, axis=1)
    rng = np.random.default_rng(int(seed))
    samples = values[rng.integers(len(values), size=(int(replicates), len(values)))].mean(1)
    gain = float(values.mean())
    band = 1.96 * float(samples.std(ddof=1))
    return dict(gain=gain, band=band, lower=gain-band, upper=gain+band, n_rows=len(values),
                estimator='Conditional same-ID own-inner actual-checkpoint row bootstrap',
                parent_error_variance_not_used=True, independent_training_variance=False,
                validation_selection_reused=True, related_fold_views=True)


def _settings(policy):
    p = {} if policy is None else dict(policy)
    rule = p.get('selected_rule', p.get('rule', DEFAULT_RULE))
    if rule not in RULES:
        raise ValueError('Unknown finite allocation rule')
    grace = int(p.get('minimum_observation_steps', GRACE))
    cap = int(p.get('maximum_steps', CAP))
    minimum = float(p.get('minimum_gain', MINIMUM_GAIN))
    if grace != GRACE or not 2048 <= cap <= 8192 or minimum != MINIMUM_GAIN:
        raise ValueError('Crossfit observation and tolerance are fixed; additional cap must be root cost-bound')
    return rule, grace, cap, minimum


def _band(value):
    if value is None:
        return None
    for key in ('gain', 'band', 'lower', 'upper'):
        if key not in value or not math.isfinite(float(value[key])):
            raise ValueError('Finite actual checkpoint interval required')
    if value['band'] < 0 or value['lower'] > value['upper']:
        raise ValueError('Invalid actual checkpoint interval')
    return value


def decide(row, remaining_seconds, policy=None):
    rule, grace, cap, minimum = _settings(policy)
    done = int(row['completed_steps'])
    future = sorted({int(x) for x in row['rungs'] if done < int(x) <= cap})
    if done >= cap or not future:
        return dict(action='stop', reason='predeclared_cap_or_declared_rungs_completed',
                    learned_stop=False, incumbent_preserved=True, completed_steps=done)
    target = future[0]
    cost = 7. + max(.001, float(row.get('seconds_per_step', .12))) * max(0, target-done) * 1.5
    if not math.isfinite(cost) or not math.isfinite(float(remaining_seconds)):
        raise ValueError('Finite time/cost boundary required')
    if remaining_seconds < cost:
        return dict(action='stop', reason='insufficient_remaining_wall_time', estimated_seconds=cost,
                    learned_stop=False, incumbent_preserved=True)
    common = dict(target_steps=target, estimated_seconds=cost,
                  minimum_observation_steps=grace, policy_rule=rule,
                  incumbent_preserved=True, parent_error_variance_not_used=True)
    if done < grace:
        return dict(action='continue', reason='cold_role_encoder_observed_at0_256_1024_2048', **common)
    if rule == 'static_observed':
        return dict(action='deepen', reason='static_predeclared_cap_schedule', **common)
    adjacent = _band(row.get('last_adjacent'))
    best = _band(row.get('last_vs_prior_incumbent'))
    if adjacent is None or best is None:
        return dict(action='deepen', reason='missing_actual_checkpoint_pair_one_finite_rung', **common)
    confidently_declines = adjacent['upper'] < -minimum and best['upper'] < -minimum
    if rule == 'conditional_two_declines' and confidently_declines:
        feedback = row.get('feedback', [])
        prior = _band(feedback[-2]) if len(feedback) >= 2 else None
        confidently_declines = prior is not None and prior['upper'] < -minimum
    if confidently_declines:
        return dict(action='stop', reason='actual_latest_confident_decline_and_below_prior_best',
                    adjacent=adjacent, vs_prior_best=best, learned_stop=True, **common)
    equivalent = max(abs(adjacent['lower']), abs(adjacent['upper'])) <= minimum and best['upper'] <= minimum
    if equivalent:
        return dict(action='stop', reason='actual_latest_conditionally_equivalent_gain',
                    adjacent=adjacent, vs_prior_best=best, learned_stop=True, **common)
    return dict(action='deepen', reason='positive_actual_checkpoint_gain' if adjacent['lower'] > 0 else 'uncertain_gain_one_finite_rung',
                adjacent=adjacent, vs_prior_best=best, **common)


def _group(row):
    base = row.get('base_job', {})
    config = base.get('config', row.get('config', {}))
    fold = base.get('fold', row.get('fold', 'unknown'))
    origin = config.get('origin', 'unknown')
    risk = config.get('policy_group', config.get('risk', config.get('training_risk',
           config.get('association_risk', config.get('method', config.get('id', 'unknown'))))))
    label_space = config.get('label_space', config.get('target',
                  'residual' if config.get('support_residual', True) else 'absolute'))
    return '|'.join(map(str, (fold, origin, label_space, risk)))


def fit_feedback(jobs, history_prior=None):
    values = list(jobs.values()) if isinstance(jobs, dict) else list(jobs)
    groups = {}
    for row in values:
        key = _group(row)
        g = groups.setdefault(key, dict(mean=0., variance=PRIOR_VARIANCE,
            actual_feedback_count=0, actual_chains=0, measured_latest_deltas_vs_strong=[],
            used_actual_refs=[], seconds_per_step=[], observations=[], strong_observations=[]))
        base = row.get('base_job', {})
        if base.get('stage', 'inner') != 'inner':
            raise ValueError('Only own-inner feedback can enter allocation')
        history = row.get('feedback', [])[-3:]
        if not history:
            continue
        g['actual_chains'] += 1
        g['seconds_per_step'].append(max(.001, float(row.get('seconds_per_step', .12))))
        strong = row.get('strongest_registered_own_inner_control')
        metrics = row.get('latest_metrics')
        if strong is not None and metrics is not None:
            delta = float(metrics['score']) - float(strong['metrics']['score'])
            if not math.isfinite(delta):
                raise ValueError('Actual finite own-inner control delta required')
            g['measured_latest_deltas_vs_strong'].append(delta)
            actual_band = _band(strong.get('conditional_paired_gain'))
            if actual_band is not None:
                if abs(float(actual_band['gain'])-delta) > 1e-7:
                    raise ValueError('Actual same-fold strongest paired reward/score mismatch')
                variance = max((float(actual_band['band'])/1.96)**2, 1e-10)
                g['strong_observations'].append((delta,variance))
                g['used_actual_refs'].append({k:strong[k] for k in
                    ('actual_same_fold_prediction_sha256','actual_source_RESULT_sha256') if k in strong})
        # Correlated checkpoints are capped at one effective precision unit per
        # chain. No cross-fold pooling and no transfer of measured arm outcomes.
        weight = 1. / len(history)
        for item in history:
            _band(item)
            variance = max((float(item['band'])/1.96)**2, 1e-10)
            g['observations'].append((float(item['gain']), variance, weight))
            g['actual_feedback_count'] += 1
            reference = {k:item[k] for k in ('RESULT_sha256', 'INNER_METRIC_sha256', 'completed_steps', 'previous_steps') if k in item}
            if reference:
                g['used_actual_refs'].append(reference)
    for g in groups.values():
        precision = 1. / PRIOR_VARIANCE
        natural_mean = 0.
        for gain, variance, weight in g.pop('observations'):
            precision += weight/variance
            natural_mean += weight*gain/variance
        g['variance'] = 1./precision
        g['mean'] = natural_mean/precision
        g['std'] = math.sqrt(g['variance'])
        strong_precision=1./PRIOR_VARIANCE
        strong_natural=0.
        observations=g.pop('strong_observations')
        # Several chains of the same declared kind remain related. The total
        # precision weight of this reused development control comparison is1.
        for delta,variance in observations:
            weight=1./len(observations)
            strong_precision += weight/variance
            strong_natural += weight*delta/variance
        g['strong_reward_mean']=strong_natural/strong_precision
        g['strong_reward_variance']=1./strong_precision
        g['strong_reward_std']=math.sqrt(g['strong_reward_variance'])
        g['actual_strong_reward_count']=len(observations)
        g['posterior_kind'] = 'conditional_correlated_feedback_Normal_approximation'
        g['independent_trials_claimed'] = False
        g['unknown_arm_score_fabricated'] = False
    return dict(version=POLICY_VERSION, groups=groups, source='actual_completed_own_inner_latest_checkpoint_pairs',
                history_prior_used=False, history_prior_note='Other historical mechanisms are not exchangeable RNC outcome priors.',
                related_fold_views=True, development_selection_reused=True, noise_floor_calibrated=False,
                outer_or_official_reward_used=False, empirical_Bayesian_priority_only=True)


def priority(row, feedback_model=None, policy=None):
    rule, grace, _, _ = _settings(policy)
    done = int(row['completed_steps'])
    if done < grace:
        return 1e6 - float(max(0, done)) - float(row.get('created_order', 0)) * 1e-3
    if rule == 'static_observed':
        return -float(done) - float(row.get('created_order', 0)) * 1e-3
    model = fit_feedback([row]) if feedback_model is None else feedback_model
    group = model.get('groups', {}).get(_group(row))
    mean = 0. if group is None else float(group['mean'])
    std = math.sqrt(PRIOR_VARIANCE) if group is None else float(group['std'])
    cost = max(.001, float(row.get('seconds_per_step', .12)))
    # Gaussian upper allocation score controls order only. It is not a claimed
    # expected score for an unmeasured branch or a significance test.
    upper = max(0., mean + .25*std)
    strong_upper=0. if group is None else max(0.,float(group['strong_reward_mean'])+.25*float(group['strong_reward_std']))
    return (upper + strong_upper + MINIMUM_GAIN)/math.sqrt(cost) - float(done)*1e-12
