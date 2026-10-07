"""Read complete C005 feedback and preserve the actual structural decisions."""
from runner import ROOT, read, save, sha, now


def review():
    experiments=read(ROOT/'proposals/C005_reliable_and_rational.json')['experiments']
    rows=[]
    for exp in experiments:
        eid=exp['experiment_id'];precursor=exp['mechanism_parent_experiment']
        for fold in ('dev0','dev1','dev2'):
            path=ROOT/'results'/f'{eid}__261001__{fold}.json';r=read(path)
            if not r or r['status']!='completed' or not r['protocol_valid']:
                raise ValueError('Only completed valid feedback is evidence')
            c=read(r['curves_path']);oldpath=ROOT/'results'/f'{precursor}__261001__{fold}.json';old=read(oldpath)
            phases=[]
            for phase,key in (('distill','distill_epochs'),('energy','energy_epochs'),('physical','epochs')):
                if key not in r['selected_settings']:continue
                series=[q for q in c['selection'] if q.get('phase','physical')==phase]
                chosen=next(q for q in series if q['epoch']==r['selected_settings'][key])
                phases.append({'phase':phase,'chosen_epoch':r['selected_settings'][key],
                    'initial_selection_objective':series[0]['selection_objective'],
                    'chosen_selection_objective':chosen['selection_objective'],
                    'last_selection_objective':series[-1]['selection_objective'],
                    'last_train_metrics':series[-1].get('train')})
            steps=r['same_weights_step_ablation']
            rows.append({'id':eid,'fold':fold,'record_sha256':sha(path),'curve_sha256':sha(r['curves_path']),
                'delta_T2':r['metrics']['score_delta_vs_same_local_parent'],
                'precursor_id':precursor,'precursor_sha256':sha(oldpath),
                'delta_precursor':r['metrics']['test_full']['score']-old['metrics']['test_full']['score'],
                'train_metrics':r['metrics']['train_full'],'outer_metrics':r['metrics']['test_full'],
                'settings':r['selected_settings'],'selected_iterations':r['selected_iterations'],
                'K3_minus_K0':steps['3']['metrics']['score']-steps['0']['metrics']['score'] if steps else None,
                'phase_curves':phases})
    summary=[]
    for exp in experiments:
        rr=[r for r in rows if r['id']==exp['experiment_id']]
        summary.append({'id':exp['experiment_id'],
            'mean_delta_T2':sum(r['delta_T2'] for r in rr)/len(rr),
            'mean_delta_precursor':sum(r['delta_precursor'] for r in rr)/len(rr),
            'all_three_fold_gains_vs_precursor':all(r['delta_precursor']>0 for r in rr)})
    record={'created_at':now().isoformat(),'scope':'LOCAL ONLY; three reused historical partitions, not independent unseen worlds',
        'rows':rows,'summary':summary,
        'decisions':[
            'C020 Attention shared-input reliable energy improves on C013 in all three local folds, but remains below the exact fold-local T2 parent.',
            'C018/C019 independent shared functions and learned reliability have mixed gains; their unchanged recipe is not promoted.',
            'Physical all-parameter refinement is rejected at epoch zero on two C020 folds and one C019 fold despite improving train fit. Test a different optimization scope, not more epochs/seeds.',
            'Rational and polynomial parent corrections mostly select zero epochs; independent pair models are inferior on both train and outer data. Retire unchanged pair-function recipes.',
            'Same-checkpoint K3 helps these learned-energy models, but lowering energy alone does not establish superiority over T2.'
        ],
        'next_learning_hypothesis':'Separate learned-energy acquisition from physical-label adaptation: freeze the energy core or input representation and fit only readout/target heads. This tests whether joint refinement disrupts the transferred conditional function.',
        'hypothesis_not_confirmed_cause':True,'no_official_score_inputs':True,'no_promotable_candidate_claim':True}
    save(ROOT/'C005_STRUCTURES_REVIEW.json',record)
    state=read(ROOT/'SUPERVISOR_STATE.json')
    state['reviewed_jobs']=sorted(set(state['reviewed_jobs']+[e['experiment_id']+'__261001' for e in experiments]))
    state['reviewed_evidence_notes']=sorted(set(state.get('reviewed_evidence_notes',[])+['C005_STRUCTURES_REVIEW.json']))
    state['last_review_path']=str(ROOT/'C005_STRUCTURES_REVIEW.json')
    state['next_proposal']='C006_frozen_physical.json';save(ROOT/'SUPERVISOR_STATE.json',state)
    return summary


if __name__=='__main__':
    import json
    print(json.dumps(review(),ensure_ascii=False,indent=2))
