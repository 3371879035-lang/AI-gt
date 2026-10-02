"""Review completed sparse-member folds; do not fabricate pending controls."""
from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from review_expert_complete import read,contrast
ROOT=Path(__file__).resolve().parent

def main():
    out=ROOT/'REVIEW_31A.json'
    if out.exists():raise FileExistsError('Already reviewed')
    observed=[];controls=[];new=[]
    for fold in ('dev0','dev1','dev2'):
        v,c,a,row=read('E329_WarmSparsePhysicalLAD',fold)
        if not np.array_equal(a['pred'][:,0],a['parent'][:,0]):raise ValueError('Changed Iron')
        stages=[]
        for stage in ('selection','refit'):
            cert=c[stage][0]['head_LP_certificates']
            stages.append(dict(stage=stage,all_optimal=all(s['success'] and s['status']==0 for s in cert),
                heads=len(cert),nonzero_slopes=[s['nonzero_slopes'] for s in cert],
                max_primal_violation=max(s['max_constraint_violation'] for s in cert),
                max_absolute_duality_gap=max(abs(s['duality_gap']) for s in cert),
                representative_certificates=cert[:1],fit_Time_mae=c[stage][0]['fit_Time_mae']))
        row['stages']=stages;observed.append(row);new.append(v['job_id'])
        b,_,ba,_=read('E326_Frozen13ExpertControl',fold)
        controls.append(dict(fold=fold,**contrast(v,b,a,ba)))
    save(out,dict(time=datetime.now(timezone.utc).isoformat(),batch=31,
        status='PARTIAL:3 sparse-member folds; other LP controls retain pending/unreviewed status',
        observed=observed,matched_subset_controls=controls,
        findings=[
            'Sparse-member LP W07 deltas -.016142648/-.004582885/-.003558397. Every optimality certificate read; support activation is recorded per actual head, not inferred from one example. All slopes disappear in the representative first head in all three outer refits. No gain from this frozen-body sparse recipe.',
            'Retire further coefficient/penalty/seed rotations for this recipe. Pending dense/basis/origin controls remain legitimate comparators, not presumed failures. New priority pilot learns raw-field encoders and changes stochastic representation learning, both targets, without W07 fallback.',
            'Budget change:four high-priority pilot jobs, two mechanism pairs on dev0 first; no automaticthree-fold expansion. Codex must read learned KL/posterior/state trajectories and exact controls before new folds or new mechanisms. A dev0 failure alone is not universal proof; repeated observed dev0 is not independent confirmation.'
        ],LOCAL_ONLY=True,reused_dev=True,official_scores_used=False))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for jid in new:
        if jid not in ledger:ledger.append(jid)
    save(ROOT/'reviewed_jobs.json',ledger)
    print(json.dumps(dict(reviewed=len(ledger),deltas=[v['delta'] for v in observed],
        nonzeros=[v['stages'][1]['nonzero_slopes'] for v in observed])))

if __name__=='__main__':main()
