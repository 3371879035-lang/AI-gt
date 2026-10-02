from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_20.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    ids=('E280_GlobalWarmFunctionPosterior','E281_RawLinearEvidenceControl')
    observed=[];lookup={};controls=[];new=[]
    for eid in ids:
        for fold in ('dev0','dev1','dev2'):
            v,c,a,row=read(eid,fold);lookup[eid,fold]=(v,a);new.append(v['job_id'])
            if not np.array_equal(a['pred'][:,0],a['parent'][:,0]):raise ValueError('Iron changed')
            d=a['pred'][:,1]-a['parent'][:,1]
            row['Time_correction']=dict(mean=float(d.mean()),std=float(d.std()),mean_abs=float(np.abs(d).mean()))
            row['Iron_bitwise_equal']=True;row['stages']=[]
            for stage in ('selection','refit'):
                q=c[stage][-1];t=q['fit_spectral_trace']
                vals=[s['negative_log_marginal_likelihood'] for s in t if 'negative_log_marginal_likelihood' in s]
                row['stages'].append(dict(stage=stage,first_evidence=vals[0],last_evidence=vals[-1],
                    last_evaluations=vals[-5:],optimizer=t[-1],expert_group_sizes=q['expert_group_sizes'],
                    physical_residual_center=q['physical_residual_center'],physical_residual_scale=q['physical_residual_scale']))
            observed.append(row)
    for fold in ('dev0','dev1','dev2'):
        v,a=lookup[ids[0],fold];b,ba=lookup[ids[1],fold]
        controls.append(dict(fold=fold,experiment=ids[0],**contrast(v,b,a,ba)))
        b,_,ba,_=read('E268_WarmExpertAdditiveResidualGP',fold)
        controls.append(dict(fold=fold,experiment=ids[0],**contrast(v,b,a,ba)))
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),batch=20,status='COMPLETE:6of6',
        observed=observed,exact_controls=controls,findings=[
            'Warm and raw global posteriors both lose W07 in dev0/dev2 and gain only .000385 in dev1. Warm deltas -.002253739/+.000385284/-.001307468. No stable candidate.',
            'All twelve selection/refit variance optimizers converge in16-22 iterations. Signal variance reaches1e-6 lower bound, noise about1.001-1.003, effective degrees of freedom .0010-.0014. Warm rank330-361 versus raw9 does not create residual signal under this likelihood.',
            'Output correction standard deviation1.8e-5-4.5e-5 seconds: essentially the current-fit residual median shift, not a learned sample-dependent correction. The method is active and converged but evidence suppresses global linear residual function amplitude; not an excuse to loosen bounds or rotate seeds.',
            'Same warm RBF comparator improves dev0 by.002529 and worsens dev2 by.004217 relative to this global model. RBF sometimes fits noise while global evidence collapses; neither is a reliable query gain. This does not prove all residual signal absent.',
            'Next mechanism changes origin and objective: shared distributional tree splits from current-fit cumulative response indicators, full official row fields, empirical leaf-distribution mixture median. Same-partition mean and scalar-regression-split median controls, plus residual-origin contrast, distinguish split criterion, output statistic and origin. Do not continue Gaussian signal/noise/length/bound sweeps.'
        ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False)))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in new:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger);print(json.dumps(dict(reviewed=len(ledger),new=6)))

if __name__=='__main__':main()
