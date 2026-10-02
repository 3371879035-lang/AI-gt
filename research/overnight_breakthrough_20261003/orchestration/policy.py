"""Locally executable history-conditioned budget policies, not full Dream-RSI/RRSI.

Only own-inner measurements enter decisions.  Official aggregate scores are
direction metadata only; outer labels and the sealed confirmation are excluded.
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
import math
import numpy as np


@dataclass(frozen=True)
class Policy:
    name: str = 'depth_preserving_v1'
    cold_grace: int = 8192
    max_steps: int = 32768
    plateau_checkpoints: int = 4
    noise_multiplier: float = 1.96
    exploration_share: float = .25
    cost_exponent: float = .5
    minimum_signal: float = 1e-4


POLICIES = [
    Policy('incumbent_cost_v1', exploration_share=.10, cost_exponent=1.),
    Policy('depth_preserving_v1', exploration_share=.25, cost_exponent=.5),
    Policy('noise_novelty_v1', exploration_share=.40, cost_exponent=.25),
]


def paired_noise(candidate, reference, seed=20261003, replicates=400):
    """Conditional paired-row bootstrap. This is NOT independent run variance.

    Inputs are per-row scaled absolute losses, with each column divided by the
    OWN inner target mean, so score gain = 50*mean(sum(reference-candidate)).
    Related dev views, reused selection and stochastic-training variance remain.
    """
    candidate=np.asarray(candidate, dtype=float)
    reference=np.asarray(reference, dtype=float)
    if candidate.shape!=reference.shape or candidate.ndim!=2 or candidate.shape[1]!=2:
        raise ValueError('Expected matched N x 2 own-inner loss arrays')
    if len(candidate)<2 or not np.isfinite(candidate).all() or not np.isfinite(reference).all():
        raise ValueError('Noise calibration requires finite matched rows')
    differences=50*np.sum(reference-candidate,axis=1)
    rng=np.random.default_rng(seed)
    samples=np.mean(differences[rng.integers(0,len(differences),(replicates,len(differences)))],axis=1)
    gain=float(differences.mean()); band=float(samples.std(ddof=1)*1.96)
    return dict(gain=gain,band=band,se=float(samples.std(ddof=1)),
                lower=gain-band,upper=gain+band,n_rows=len(candidate),
                calibration='paired conditional own-inner row bootstrap',
                independent_run_noise_calibrated=False,development_selection_reused=True,
                outer_or_official_used=False)


def curve_summary(curves):
    points=[]
    for row in curves:
        step=int(row.get('step',row.get('steps',0)))
        score=row.get('inner_score',row.get('selection',{}).get('score'))
        fit=row.get('fit_score',row.get('training',{}).get('score'))
        if score is not None and fit is not None:
            points.append(dict(step=step,inner=float(score),fit=float(fit)))
    points.sort(key=lambda row:row['step'])
    if not points:return dict(points=[],completed=0,best=-math.inf,latest=-math.inf)
    tail=points[-4:]
    inner_slope=tail[-1]['inner']-tail[0]['inner'] if len(tail)>1 else 0.
    fit_slope=tail[-1]['fit']-tail[0]['fit'] if len(tail)>1 else 0.
    return dict(points=points,completed=points[-1]['step'],best=max(p['inner'] for p in points),
                latest=points[-1]['inner'],inner_slope=inner_slope,fit_slope=fit_slope)


def decide(policy, curves, rungs, elapsed, remaining_seconds, checkpoint_exists,
           noise=None, cold=True, branch_available=False):
    """A scientific action is explicit. No fixed feedback-wave counter exists."""
    summary=curve_summary(curves);done=summary['completed']
    maximum=min(policy.max_steps,max(rungs));future=[r for r in rungs if r>done and r<=maximum]
    if not future:
        return dict(action='stop',reason='predeclared_maximum_resource_completed',steps=done)
    target=future[0]
    estimate=max(.01,elapsed/max(1,done))*(target-done)*1.5
    if remaining_seconds<estimate:
        return dict(action='stop',reason='insufficient_wall_time_for_next_checkpoint',steps=done,
                    estimated_seconds=estimate)
    if done and not checkpoint_exists:
        return dict(action='blocked',reason='resume_checkpoint_missing_not_restartable',steps=done)
    if cold and done<policy.cold_grace:
        return dict(action='continue',reason='cold_representation_grace_no_early_prune',
                    target_steps=target,estimated_seconds=estimate)
    points=summary['points']
    post_grace=[p for p in points if p['step']>=policy.cold_grace]
    recent=post_grace[-policy.plateau_checkpoints:]
    prior=points[:-len(recent)] if recent else points
    old_best=max([p['inner'] for p in prior],default=-math.inf)
    floor=max(policy.minimum_signal,(noise or {}).get('band',0.))
    no_new_high=(len(recent)>=policy.plateau_checkpoints and prior and
                 max(p['inner'] for p in recent)<=old_best+floor)
    if no_new_high:
        return dict(action='deepen' if branch_available else 'stop',
                    reason='post_grace_paired_noise_plateau' if noise else 'post_grace_checkpoint_plateau_uncalibrated',
                    steps=done,noise_band=floor,fit_slope=summary.get('fit_slope'),
                    inner_slope=summary.get('inner_slope'))
    return dict(action='continue',reason='measured_learning_or_incomplete_plateau_evidence',
                target_steps=target,estimated_seconds=estimate,noise_band=floor)


def priority(policy, state, known_component_yield=None):
    """Rank resource allocations from observed inner history, never unknown scores."""
    summary=curve_summary(state.get('curves',[]));done=summary['completed']
    cost=max(float(state.get('seconds_per_step',.1)),1e-6)**policy.cost_exponent
    if done<policy.cold_grace:
        protected=10.+(policy.cold_grace-done)/max(1,policy.cold_grace)
    else:protected=0.
    gain=max(0.,summary.get('inner_slope',0.))
    noise=(state.get('noise') or {}).get('band',0.)
    component=state.get('component','unknown')
    yields=known_component_yield or {}
    prior=float(yields.get(component,0.))
    novelty=policy.exploration_share if component not in yields else 0.
    return (protected+max(0.,gain-noise)+max(0.,prior)+novelty)/cost


def policy_dict(policy):
    return asdict(policy)
