"""Learned continuation priority for a finite independently tested grammar.

Each posterior sees only its own completed inner measurements. It changes real
dispatch order among nine chains competing for at most eight GPU worker slots.
The 20k cold budget is declared, not a learned convergence claim. No invented
scores for unseen arms and no complete open-ended Dream-RSI/RRSI claim.
"""
import numpy as np

RUNGS = [0, 500, 2000, 6000, 12000, 20000]


def priority(points, seconds_per_update):
    if not points:
        return dict(acquisition=1e30, reason='unobserved arm receives declared cold observation; no score assigned',
                    actual_feedback_points=0, unseen_score_invented=False)
    steps = np.array([p['step'] for p in points], float)
    scores = np.array([p['score'] for p in points], float)
    assert len(steps) == len(set(steps)) and (np.diff(steps) > 0).all()
    current = int(steps[-1])
    if current >= RUNGS[-1]:
        return dict(action='administrative_cap', reason='20k real updates completed; no learned convergence claim',
                    actual_feedback_points=len(points), unseen_score_invented=False)
    target = next(t for t in [6000, 12000, 20000] if t > current)
    if current < 6000:
        return dict(action='continue', target=6000, acquisition=1e20,
                    reason='complete declared 6k cold observation with real model/optimizer/RNG state',
                    actual_feedback_points=len(points), unseen_score_invented=False)
    x = np.log1p(steps / 2000.)
    q = np.log1p(target / 2000.)
    # The nonstationary mean is fit to observed late learning, avoiding automatic
    # reversion of a cold rising curve to its poor initialization score.
    tail = min(3, len(x))
    basis = np.column_stack([np.ones(tail), x[-tail:]])
    coef = np.linalg.solve(basis.T @ basis + np.diag([1e-8, .1]), basis.T @ scores[-tail:])
    mean_train = coef[0] + coef[1] * x
    mean_query = float(coef[0] + coef[1] * q)
    def kernel(a, b):
        return .25 * np.exp(-.5 * (a[:,None] - b[None,:]) ** 2)
    noise = np.maximum(np.array([p.get('paired_se', .02) for p in points]), .005)
    K = kernel(x, x) + np.diag(noise**2) + np.eye(len(x)) * 1e-8
    k = kernel(x, np.array([q]))[:,0]
    posterior_mean = mean_query + float(k @ np.linalg.solve(K, scores - mean_train))
    posterior_sd = float(np.sqrt(max(0., .25 - k @ np.linalg.solve(K, k))))
    expected_upper_gain = posterior_mean + posterior_sd - float(scores.max())
    cost = max(1., (target - current) * seconds_per_update)
    return dict(action='continue', target=target, acquisition=max(0., expected_upper_gain) / cost,
        reason='own completed feedback posterior determines competing dispatch order; full cold budget retained',
        posterior_mean=posterior_mean, posterior_sd=posterior_sd,
        upper_gain_over_own_best=expected_upper_gain, predicted_seconds=cost,
        actual_feedback_points=len(points), unseen_score_invented=False,
        uncertainty_scope='conditional same-row uncertainty; independent training noise uncalibrated')
