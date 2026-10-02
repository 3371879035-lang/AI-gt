"""Review the remaining sixteen batch41 pilots once, without a training wait."""
from pathlib import Path
from datetime import datetime,timezone
import json,numpy as np
from controller import save
from review_expert_complete import read,contrast
from review_interaction_gp_partial import digest
ROOT=Path(__file__).resolve().parent
IDS=['E374_SoftBranchesAll_Time','E375_HardAffineSchema_Time','E376_HardAffineResidual_Time',
     'E377_FrozenAffineResidual_Time','E378_HardAffineAll_Iron','E379_FrozenAffineAll_Iron',
     'E380_HardAffineResidual_Iron','E381_FrozenAffineResidual_Iron']

def main():
    dest=ROOT/'REVIEW_41B.json'
    if dest.exists():raise FileExistsError('Immutable review exists')
    rows=[];lookup={};jobs=[];controls=[]
    for e in IDS:
        for f in ['dev0','dev1']:
            v,c,a,row=read(e,f);s=v['selected_settings'];t=0 if s['target']=='iron' else 1
            assert v['source_hash']=='7e4e3177fde82b0c96e711701e00d456d7e1f4e70655f91dac860eadbd2c5292'
            assert digest(Path(v['model_path']))==v['model_sha256']
            assert not v['outer_labels_used_for_selection'] and not v['official_scores_used_for_fit_calibration_or_reward']
            np.testing.assert_allclose(np.abs(a['pred']-a['truth']).sum(0)/np.abs(a['truth']).sum(0),
                [v['metrics']['wmape_iron'],v['metrics']['wmape_time']],rtol=0,atol=1e-14)
            assert np.array_equal(a['pred'][:,1-t],a['parent'][:,1-t])
            if not s['enabled']:assert np.array_equal(a['pred'],a['parent'])
            chosen=[q for q in c['selection'] if q['epoch']==s['epochs']]
            assert len(chosen)==1
            row.update(unchanged_target_bitwise_equal=True,disabled_is_exact_parent=not s['enabled'],
                query_minus_fit_target_MAE=v['metrics']['mae'][t]-v['train_metrics']['mae'][t],
                model_sha256=v['model_sha256'],selected_selection_trace=chosen[0],
                traces={st:dict(first=c[st][:2],last=c[st][-2:]) for st in ['selection','refit']})
            rows.append(row);lookup[e,f]=(v,a);jobs.append(v['job_id'])
    for e,b in [(IDS[0],'E372_HardAffineAll_Time'),(IDS[1],'E372_HardAffineAll_Time'),
                (IDS[2],IDS[3]),(IDS[4],IDS[5]),(IDS[6],IDS[7])]:
        for f in ['dev0','dev1']:
            v,a=lookup[e,f];bv,bc,ba,br=read(b,f)
            controls.append(dict(arm=e,fold=f,**contrast(v,bv,a,ba)))
    assert all(row['delta']<=0 for row in rows)
    save(dest,dict(time=datetime.now(timezone.utc).isoformat(),batch=41,status='COMPLETE:16 remaining pilots; earlier4 retain REVIEW41A chronology',
        observed=rows,exact_controls=controls,findings=[
            'All20 batch41 pilots fail to improve matched lawful W07. Soft branches improve the weak hard Time controls +.559030/+.326158 but W07 -.476375/-.644581. Historical Time schema improves hard all-field +.495841/+.288286 but W07 -.539563/-.682453. No depth/count/temperature/ridge/seed rotation follows.',
            'Soft refit learns28/19 chosen-feature changes, hard Time-schema36/25. Actual route/affine response learning is present, but soft query6.067/6.159 seconds and schema query6.230/6.255 still exceed W07 4.835/4.519. The softer conditional computation transfers better than hard global routing here, not a proof of a universal algorithm preference.',
            'Iron hard direct beats frozen+.057946/+.127230 but W07 -.869961/-.813101. Fit19.326/19.689kg versusquery29.692/28.814kg shows a large gap. Its selected feature indices remain unchanged; thresholds actually move .132447/.111169. Do not falsely claim feature selection learned on Iron or blame an unverified implementation defect.',
            'Time OOF residual hard selects1/identity and frozen5/identity; W07 -.030043/0 and -.031037/0. Iron OOF residual hard and frozen select exact parent identity on both folds. Epoch0 fit-label initialization is not identity; enabledFalse explicitly implements identity. No residual candidate established.',
            'Next hypothesis requires a different representation: input-dependent sparse field masks with sequential conditional feature transformations and shared/step-specific GLU learning, rather than fixed global field presence or hard axis-aligned regimes. Architecture-only TabNet inspiration; no implementation, queue or predictive gain implied by this review. Computational decision steps are not sample chronology. Compare learned masks to dense/open masks and no-reuse-prior, preserve dedicated lawful Iron/residual origins and inner target-MAE scope.',
            'KAN was considered but this session already ran compositional FastKAN-inspired edge functions and joint PC in batch3; do not relaunch an old family merely because a new paper link was found. PC/Attention opportunities remain for causally distinct mechanisms, without requiring every new algorithm to carry an unsubstantiated PC module.'
        ],LOCAL_ONLY=True,reused_dev=True,no_untouched_confirmation=True,official_scores_used=False))
    ledger=json.loads((ROOT/'reviewed_jobs.json').read_text('utf8'))
    for j in jobs:
        if j not in ledger:ledger.append(j)
    save(ROOT/'reviewed_jobs.json',ledger)
    print(json.dumps(dict(reviewed=len(ledger),newly_reviewed=16,controls=controls)))
if __name__=='__main__':main()
