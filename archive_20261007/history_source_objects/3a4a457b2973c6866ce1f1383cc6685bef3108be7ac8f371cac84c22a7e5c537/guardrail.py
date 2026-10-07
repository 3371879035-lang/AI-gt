from __future__ import annotations
import math, statistics

def _stage(xs):
    xs=[float(x) for x in xs]
    if len(xs)<3: raise ValueError('need at least 3 folds')
    mean=statistics.fmean(xs)
    sd=statistics.stdev(xs) if len(xs)>1 else 0.0
    se=sd/math.sqrt(len(xs))
    return {'n':len(xs),'wins':sum(x>0 for x in xs),'mean':mean,'std':sd,
            'min':min(xs),'max':max(xs),'lcb95':mean-1.96*se}

def evaluate_family(proposal, critic, exposure, *, min_effect=0.002,
                    worst_floor=-0.005, min_win_rate=0.8,
                    exposure_lambda=0.001):
    p=_stage(proposal); c=_stage(critic); exposure=max(0,int(exposure))
    penalty=exposure_lambda*math.log1p(exposure)
    robust=min(p['lcb95'],c['lcb95'])-penalty
    reasons=[]
    if p['wins']/p['n'] < min_win_rate or c['wins']/c['n'] < min_win_rate:
        reasons.append('win_rate')
    if min(p['min'],c['min']) < worst_floor: reasons.append('worst_fold')
    if min(p['mean'],c['mean']) < min_effect: reasons.append('minimum_effect')
    if robust <= 0: reasons.append('search_exposure_adjusted_lcb')
    return {'promote':not reasons,'reasons':reasons,'proposal':p,'critic':c,
            'exposure':exposure,'exposure_penalty':penalty,'robust_score':robust}
