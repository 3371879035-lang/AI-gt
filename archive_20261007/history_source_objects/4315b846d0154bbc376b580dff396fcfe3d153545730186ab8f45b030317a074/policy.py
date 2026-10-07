"""Supervised Bayesian continuation selection, not RL or full Dream-RSI.

An independently updated GP fits each chain's own recorded inner measurements.
It predicts the next declared rung and logs uncertainty, cost and actual action.
Query-row resampling noise is conditional, not independently calibrated training
noise. Unknown mechanisms/outcomes never receive invented rewards.
"""
import numpy as np

RUNG_POINTS=[0,500,1000,2000,4000,6000]

def select(points, historical_best, cost_per_update, grace=2000,
           mode='posterior_cumulative',rungs=None):
    assert mode in ['posterior_only','posterior_cumulative','posterior_trend_guarded','baseline_anchor_guarded']
    rungs=RUNG_POINTS if rungs is None else rungs
    steps=np.array([p['step'] for p in points],float)
    scores=np.array([p['score'] for p in points],float)
    assert len(steps)>0 and len(steps)==len(set(steps))
    current=int(steps.max())
    if current>=rungs[-1]:
        return dict(action='administrative_cap',reason='finite declared update limit; not learned convergence')
    target=next(k for k in rungs if k>current)
    if current<grace:
        return dict(action='continue',target=grace,reason='paired declared mechanism observation budget')
    x=np.log1p(steps/500.)
    query=np.log1p(target/500.)
    # Fixed covariance geometry; model posterior mean is learned from actual
    # feedback. This is not an HPO sweep or a learned causal uncertainty bound.
    def kernel(a,b):return .25*np.exp(-.5*(a[:,None]-b[None,:])**2/1.2**2)
    noise=np.maximum(np.array([p.get('paired_se',p.get('conditional_se',.02)) for p in points]),.005)
    prior=scores[0]
    K=kernel(x,x)+np.diag(noise**2)+np.eye(len(x))*1e-9
    k=kernel(x,np.array([query]))[:,0]
    alpha=np.linalg.solve(K,scores-prior)
    mean=float(prior+k@alpha)
    variance=max(0.,.25-float(k@np.linalg.solve(K,k)))
    std=float(np.sqrt(variance));best=max(float(scores.max()),historical_best)
    late=[p for p in points if p['step']>=500]
    no_new_high=sum(p['score']<best-.01 for p in late[-3:])
    projected_cost=float((target-current)*cost_per_update)
    info=dict(target=target,GP_predicted_score=mean,GP_standard_deviation=std,
        predicted_gain_over_best=mean-best,conditional_upper_gain=mean+1.64*std-best,
        predicted_additional_seconds=projected_cost,
        acquisition_gain_per_second=max(0.,mean+std-best)/max(1.,projected_cost),
        observed_points=len(points),unseen_outcome_used=False,
        selected_policy=mode,
        noise_scope='same-row paired conditional SE when available; training noise not independently calibrated')
    if mode=='baseline_anchor_guarded':
        # A cold improving model may wobble below its new high while still far
        # above initialization. The original weak-route problem was repeated
        # degradation below the saved starting function, not every local dip.
        below_anchor=int(sum(p['score']+1.64*p.get('paired_se',p.get('conditional_se',.02))<scores[0]-.01 for p in late[-3:]))
        info['below_initial_anchor_count']=below_anchor
        info['retained_best_step']=int(steps[np.argmax(scores)])
        if below_anchor>=3:
            return dict(**info,action='stop',reason='three paired-conditional upper bounds below saved starting function by .01; cold gains above start protected')
        return dict(**info,action='continue',reason='saved starting function has not suffered cumulative confirmed degradation; GP controls acquisition priority')
    if mode in ['posterior_cumulative','posterior_trend_guarded'] and no_new_high>=3 and scores[-1]<best-.01:
        return dict(**info,action='stop',reason='three actual post-start checkpoints below own best by .01; cumulative patience')
    # A stationary GP can revert a cold rising learning curve toward its poor
    # initial prior. A real positive adjacent observation blocks this forecast-
    # only stop; cumulative degradation still stops the chain above.
    recently_improving=bool(len(scores)>1 and scores[-1]>scores[-2])
    info['recent_actual_gain']=float(scores[-1]-scores[-2]) if len(scores)>1 else None
    info['rising_curve_protected']=mode=='posterior_trend_guarded' and recently_improving
    if mean+1.64*std<best+.005 and not info['rising_curve_protected']:
        return dict(**info,action='stop',reason='GP conditional upper gain below fixed meaningful-inner .005 floor')
    return dict(**info,action='continue',reason='learned posterior supports another bounded rung')
