"""Immutable review of actual implicit-ratio and polynomial controls."""
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
from controller import save
from review_expert_complete import read, contrast
ROOT = Path(__file__).resolve().parent

def main():
    dest = ROOT/'REVIEW_22.json'
    if dest.exists(): raise FileExistsError('Immutable review exists')
    ids = ('E286_StaticRationalTimeEquation','E287_PolynomialLADControl',
           'E288_RationalOOFResidualEquation','E289_ResidualPolynomialLADControl')
    observed=[]; lookup={}; controls=[]; new=[]
    for eid in ids:
        for fold in ('dev0','dev1','dev2'):
            v,c,a,row=read(eid,fold); lookup[eid,fold]=(v,a);new.append(v['job_id'])
            if not np.array_equal(a['pred'][:,0],a['parent'][:,0]):raise ValueError('Iron changed')
            d=a['pred'][:,1]-a['parent'][:,1]
            row['Time_correction']=dict(mean=float(d.mean()),std=float(d.std()),mean_abs=float(np.abs(d).mean()))
            row['stages']=[]
            for stage in ('selection','refit'):
                t=c[stage];lp=[r['LP'] for r in t if r['LP']]
                if any(not s['success'] or s['max_constraint_violation']>1e-6 for s in lp):
                    raise ValueError('Invalid LP evidence')
                row['stages'].append(dict(stage=stage,first=t[0],last=t[-1],
                    chosen=t[v['selected_settings']['epochs']],
                    accepted_fractions=[r['accepted_fraction'] for r in t],
                    all_LP_optimal=True,max_LP_violation=max([s['max_constraint_violation'] for s in lp] or [0.])))
            observed.append(row)
    for fold in ('dev0','dev1','dev2'):
        for arm,control in ((ids[0],ids[1]),(ids[2],ids[3])):
            v,a=lookup[arm,fold];b,ba=lookup[control,fold]
            controls.append(dict(fold=fold,experiment=arm,**contrast(v,b,a,ba),
                bitwise_same_output=bool(np.array_equal(a['pred'],ba['pred']))))
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),batch=22,status='COMPLETE:12of12',
        observed=observed,exact_controls=controls,findings=[
            'Direct rational loses matching W07 by1.434/1.454/1.629points; Time queryMAE8.54/8.22/8.83s versus fit7.45/7.42/7.18s. Polynomial controls also lose1.309/1.456/1.634points. This arithmetic representation materially underfits W07, not a large neural-network generalization gain.',
            'Learned denominator is active: direct inner D ranges roughly.598-1.780/.610-1.559/.703-1.489, with13-14 nonzero denominator channels. Rational versus polynomial is mixed(-.124659/+.001774/+.004338), not proof of useful denominator structure.',
            'Every recorded HiGHS LP is optimal with constraint violations around1e-14. Ratio backtracking accepts the first direct step then rejects all remaining steps; residual ratio accepts two then rejects the rest. This is surrogate/backtracking stagnation, not convergence of the nonconvex ratio objective or a global-optimum certificate. Do not repeat step/bound/penalty/seed rotations.',
            'Both residual arms select0/0/0, are bitwise identical per fold, and output only the current-fit residual median: W07-.002253/+.000385/-.001308. Inner fit improvements worsen held inner MAE. No candidate; all dev folds are reused.',
            'Next hypothesis changes supervised response representation: learn a continuous conditional response energy from score derivatives, rather than sparse ratios, fixed CDF bins, or quadratic decoder agreement. A bounded Fourier potential plus Gaussian tails has nonlinear response shape; integrate its density to a median. Attention/quadratic and MLP/Attention controls separate response-shape learning from the representation. It is not a larger failed Attention-PC recipe or a promise of winning accuracy.'
        ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
            LP_optimality_not_ratio_optimality=True)))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in new:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger)
    print(json.dumps(dict(reviewed=len(ledger),new=len(new),exact_controls=controls)))

if __name__=='__main__':main()
