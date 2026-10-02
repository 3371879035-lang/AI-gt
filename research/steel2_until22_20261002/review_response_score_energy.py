from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_23.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    ids=('E290_AttentionConditionalScoreEnergy','E291_AttentionQuadraticEnergyControl',
         'E292_MLPConditionalScoreEnergyControl','E293_AttentionOOFResidualScoreEnergy')
    lookup={};observed=[];controls=[];new=[]
    for eid in ids:
        for fold in ('dev0','dev1','dev2'):
            v,c,a,row=read(eid,fold);lookup[eid,fold]=(v,a);new.append(v['job_id'])
            if not np.array_equal(a['pred'][:,0],a['parent'][:,0]):raise ValueError('Iron changed')
            d=a['pred'][:,1]-a['parent'][:,1]
            row['Time_correction']=dict(mean=float(d.mean()),std=float(d.std()),mean_abs=float(np.abs(d).mean()))
            row['stages']=[]
            for stage in ('selection','refit'):
                q=c[stage];e=v['selected_settings']['epochs']
                for t in q:
                    energy=t['fit_density']['mode_inference']['normalized_response_energy']
                    if np.any(np.diff(energy)>1e-10):raise ValueError('Mode energy increased')
                    if eid==ids[1] and t['fit_density']['mean_abs_response_coefficients']!=0:
                        raise ValueError('Quadratic control has shape')
                row['stages'].append(dict(stage=stage,first=q[0],middle=q[len(q)//2],last=q[-1],
                    chosen=q[e],all_mode_energy_nonincreasing=True,
                    mode_not_deployment_median=True))
            observed.append(row)
    for fold in ('dev0','dev1','dev2'):
        v,a=lookup[ids[0],fold]
        for eid in ids[1:3]:
            b,ba=lookup[eid,fold];controls.append(dict(fold=fold,experiment=ids[0],**contrast(v,b,a,ba)))
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),batch=23,status='COMPLETE:12of12',
        observed=observed,exact_controls=controls,findings=[
            'Attention continuous score-energy loses matching W07 by1.078/1.189/1.463points; loses exact quadratic response control by.612/.769/.741points. Shape coefficients activate(meanabs .220-.223) and median shifts .266-.282 normalized units, but fitMAE6.85-7.59s/query7.54-8.41s. Representation is active; scalar density curvature learning is not adequate median learning.',
            'Quadratic control still losesW07 by.466/.420/.722points withfit4.46-5.24s/query5.59-6.52s; smaller response scale often approaches.2lowerbound. Attention versus MLP shape control mixed(+.404/-.147/-.264); MLPscore objective falls to-39..-54 despite query7.17-8.66s. A decreasing derivative objective is not a useful median or better calibrated density. Do not extend this frequency/scale/coefficient/seed recipe.',
            'Residual shape selects3/4/1epochs and losesW07-.012688/-.000264/+.000456. Later derivative fit improves sharply(-4.88/-6.55/-5.41) while innerMAE worsens5.136/4.931/4.598. No stable candidate; the tiny dev2gain is not threefold transfer.',
            'All separate response-mode energy trajectories are nonincreasing, including active nonlinear shapes, but modes are not deployed medians, full joint-PC states or an outer-selectedK. Keep this distinction; no invalid-run claim.',
            'Next mechanism directly supervises ordered conditional quantiles instead of target density curvature: noncrossing positive increments around learned median, joint latent/quantile predictive-coding inference with analytic decoder Jacobian and fit-label pinball losses. Same initialized no-inference and median-only controls test actual inference/distribution supervision; MLP and lawful residual origins test different starting points. This changes learned response states and their supervision, not Fourier frequencies or another failed PC parameter rotation.'
        ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,
            density_shape_or_energy_descent_not_accuracy=True)))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in new:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger);print(json.dumps(dict(reviewed=len(ledger),new=len(new),controls=controls)))

if __name__=='__main__':main()
