from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent

def main():
    dest=ROOT/'REVIEW_24.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    ids=('E294_AttentionOrderedQuantileJointPC','E295_OrderedQuantileNoInferenceControl',
      'E296_AttentionMedianSupervisionControl','E297_MLPOrderedQuantileJointPC','E298_AttentionOOFResidualQuantilePC')
    observed=[];new=[];lookup={};controls=[]
    for eid in ids:
        for fold in ('dev0','dev1','dev2'):
            v,c,a,row=read(eid,fold);lookup[eid,fold]=(v,a);new.append(v['job_id'])
            if not np.array_equal(a['pred'][:,0],a['parent'][:,0]):raise ValueError('Time-only changed Iron')
            d=a['pred'][:,1]-a['parent'][:,1]
            row['Time_correction']=dict(mean=float(d.mean()),std=float(d.std()),mean_abs=float(np.abs(d).mean()))
            row['stages']=[];e=v['selected_settings']['epochs']
            for stage in ('selection','refit'):
                q=c[stage]
                for t in q:
                    if t['minimum_quantile_gap']<=0 or np.any(np.diff(t['joint_energy_trajectory'])>2e-8):raise ValueError('State order or energy invalid')
                row['stages'].append(dict(stage=stage,first=q[0],middle=q[len(q)//2],chosen=q[e],last=q[-1],energy_nonincreasing=True,ordered_states=True))
            row['same_checkpoint']={}
            for k,z in v['same_checkpoint_steps'].items():
                for t in z['energy_trajectory']:
                    if t['minimum_quantile_gap']<=0 or np.any(np.diff(t['energy'])>2e-8):raise ValueError('Query diagnostic invalid')
                row['same_checkpoint'][k]=dict(metrics=z['metrics'],movement=z['movement_from_deployed_prediction'],
                  representative_first_batch=z['energy_trajectory'][0],all_batches_energy_nonincreasing=True,not_outer_step_selection=True)
            observed.append(row)
    for fold in ('dev0','dev1','dev2'):
        v,a=lookup[ids[0],fold]
        for eid in ids[1:4]:
            b,ba=lookup[eid,fold];controls.append(dict(fold=fold,experiment=ids[0],**contrast(v,b,a,ba)))
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),batch=24,status='COMPLETE:15of15',observed=observed,exact_controls=controls,
      findings=[
       'Ordered Attention joint-PC loses matchedW07 by.337438/.389197/.443206points. It loses its exact no-inference initialized control3/3 by.049425/.001287/.041676. Same-checkpointK3 beatsK0 onlydev0(+.004225), losesdev1(-.007444) anddev2(-.011014); no outerK selection. Mean absolute response motion .343/.370/.547seconds is real, not an inert code path.',
       'Joint latent and response energy decreases with positive quantile gaps on all recorded fit/query trajectories. Both state sets move, but consistency descent and noncrossing constraints are not median transfer. Selected outer-fitMAE3.59/3.93/4.17s versusquery5.71/5.51/5.81s retains a gap. Later fit objectives improve while inner selectionMAE deteriorates; not a reason to extend the failed quantile/decoder/K/seed recipe.',
       'Full quantile supervision versus median-only is mixed(+.009763/-.030988/+.023967). Attention versus MLP is mixed(+.038092/+.076400/-.037450), and all direct arms remain below W07. These exact contrasts prevent blaming every loss only on Attention or only on lack of tail supervision.',
       'Lawful residual selects8/0/8 and yields-.002012/+.000385/-.001044points. dev1positive is a constant fit-residual median shift with zero-epoch/no learned state motion, not a new network gain. Later residualfit improves while innerMAE deteriorates; no stable submission candidate.',
       'Next causal change: constructive cascade learns a new shallow module against previous prediction residual, passing previous hidden representations as extra input. Then jointly optimize all active modules on physical Time absolute error. A same-final-graph/initial-weights flat control distinguishes staged learning from capacity; Attention/MLP and log/physical/residual origins test representations and learning starts. Keep this new branch separate from retained but failed PC recipes; no assertion it already has gain.'
      ],limitations=dict(LOCAL_ONLY=True,reused_dev=True,no_untouched_confirm=True,official_scores_used=False,state_energy_not_accuracy=True)))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in new:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger)
    print(json.dumps(dict(reviewed=len(ledger),new=len(new),control_deltas=[r['delta'] for r in controls])))

if __name__=='__main__':main()
