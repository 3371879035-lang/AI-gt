"""Finite cold-grace/actual-checkpoint allocation; no parent residual noise."""
import numpy as np

def paired_band(candidate,reference,seed=20261003,replicates=1600):
    candidate=np.asarray(candidate,float);reference=np.asarray(reference,float)
    if candidate.shape!=reference.shape or candidate.ndim!=2 or candidate.shape[1]!=2 or len(candidate)<2:
        raise ValueError('Expected actual same-ID two-target checkpoint losses')
    if not np.isfinite(candidate).all() or not np.isfinite(reference).all():raise ValueError('Finite loss required')
    values=50*np.sum(reference-candidate,axis=1)
    rng=np.random.default_rng(seed);samples=values[rng.integers(len(values),size=(replicates,len(values)))].mean(1)
    gain=float(values.mean());band=1.96*float(samples.std(ddof=1))
    return dict(gain=gain,band=band,lower=gain-band,upper=gain+band,n_rows=len(values),
                estimator='Conditional same-ID own-inner actual checkpoint row bootstrap',
                independent_training_variance=False,validation_selection_reused=True,related_fold_views=True)

def decide(row,remaining_seconds,grace=8192,minimum=1e-4):
    done=int(row['completed_steps']);future=[p for p in row['rungs'] if p>done]
    if not future:return dict(action='stop',reason='predeclared32768cap_completed')
    target=future[0];cost=7.+max(.001,float(row.get('seconds_per_step',.12)))*max(0,target-done)*1.5
    if remaining_seconds<cost:return dict(action='stop',reason='insufficient_wall_time',estimated_seconds=cost)
    if done<grace:
        return dict(action='continue',reason='cold_observation_grace_not_completed',target_steps=target,estimated_seconds=cost,
                    minimum_observation_steps=grace,query_truth_in_worker=False)
    adjacent=row.get('last_adjacent');incumbent=row.get('last_vs_prior_incumbent')
    if adjacent is None or incumbent is None:
        return dict(action='deepen',reason='first_post_grace_actual_checkpoint_evidence',target_steps=target,estimated_seconds=cost)
    if adjacent['upper'] < -minimum and incumbent['upper'] < -minimum:
        return dict(action='stop',reason='actual_latest_confident_decline_and_below_prior_best',adjacent=adjacent,vs_prior_best=incumbent)
    if max(abs(adjacent['lower']),abs(adjacent['upper']))<=minimum and incumbent['upper']<=minimum:
        return dict(action='stop',reason='actual_latest_gain_conditionally_equivalent_to_zero',adjacent=adjacent,vs_prior_best=incumbent)
    return dict(action='deepen',reason='positive_actual_checkpoint_gain' if adjacent['lower']>0 else 'uncertain_gain_one_finite_rung',
                target_steps=target,estimated_seconds=cost,adjacent=adjacent,vs_prior_best=incumbent,
                parent_error_variance_not_used=True)

def priority(row):
    # Give every declared hypothesis the same cold observation opportunity first.
    done=int(row['completed_steps']);cold=int(done<8192)
    if cold:return (1.,-float(done),-float(row.get('created_order',0)))
    recent=row.get('feedback',[])[-3:]
    mu=float(np.mean([x['gain'] for x in recent])) if recent else 0.
    se=float(np.mean([x['band']/1.96 for x in recent])) if recent else 0.
    cost=max(.001,float(row.get('seconds_per_step',.12)))
    return (0.,(max(0.,mu)+.25*se+1e-4)/cost**.5,-float(done))
