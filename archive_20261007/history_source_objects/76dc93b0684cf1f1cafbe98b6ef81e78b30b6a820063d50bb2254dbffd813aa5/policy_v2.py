"""Finite actual-checkpoint improvement allocation; no parent error noise."""
import numpy as np

def paired_band(candidate,reference,seed=20261003,replicates=1600):
    candidate=np.asarray(candidate,dtype=float);reference=np.asarray(reference,dtype=float)
    if candidate.shape!=reference.shape or candidate.ndim!=2 or candidate.shape[1]!=2 or len(candidate)<2:raise ValueError('Expected same-ID N-by-2 actual losses')
    if not np.isfinite(candidate).all() or not np.isfinite(reference).all():raise ValueError('Loss must be finite')
    differences=50*np.sum(reference-candidate,axis=1)
    rng=np.random.default_rng(seed);samples=differences[rng.integers(0,len(differences),(replicates,len(differences)))].mean(1)
    gain=float(differences.mean());band=1.96*float(samples.std(ddof=1))
    return dict(gain=gain,band=band,lower=gain-band,upper=gain+band,n_rows=len(candidate),
        estimator='Actual same-ID own-inner checkpoint loss difference conditional row bootstrap',
        independent_training_variance=False,validation_selection_reused=True,related_fold_views=True)

def decide(row,deadline_seconds,minimum=1e-4):
    done=row['completed_steps'];future=[r for r in row['rungs'] if r>done]
    if not future:return dict(action='stop',reason='predeclared32768cap_completed')
    target=future[0];cost=max(.001,row['seconds_per_step'])*(target-done)*1.5
    if deadline_seconds<cost:return dict(action='stop',reason='insufficient_wall_time',estimated_seconds=cost)
    if row['new_segments']==0:return dict(action='continue',reason='selected_actual_tail_learning_one_new_rung',target_steps=target,estimated_seconds=cost)
    adjacent=row['last_adjacent'];incumbent=row['last_vs_prior_incumbent']
    if adjacent['upper'] < -minimum and incumbent['upper'] < -minimum:
        return dict(action='stop',reason='actual_latest_paired_decline_and_below_prior_incumbent',
            adjacent=adjacent,vs_prior_incumbent=incumbent)
    if max(abs(adjacent['lower']),abs(adjacent['upper']))<=minimum and incumbent['upper']<=minimum:
        return dict(action='stop',reason='actual_latest_gain_conditionally_equivalent_to_zero',adjacent=adjacent,vs_prior_incumbent=incumbent)
    reason='actual_latest_positive_checkpoint_gain' if adjacent['lower']>0 else 'uncertain_actual_checkpoint_gain_one_finite_rung'
    return dict(action='continue',reason=reason,target_steps=target,estimated_seconds=cost,
        adjacent=adjacent,vs_prior_incumbent=incumbent,parent_error_band_not_used=True)

def priority(row):
    # Empirical own-fold future gain estimate uses ONLY measured adjacent gains.
    observed=row.get('feedback',[])
    mu=float(np.mean([x['gain'] for x in observed[-3:]])) if observed else row['initial_tail_gain']
    se=float(np.mean([x['band']/1.96 for x in observed[-3:]])) if observed else row['initial_tail_band']/1.96
    return (max(0.,mu)+.25*se+1e-4)/max(row['seconds_per_step'],.001)**.5

