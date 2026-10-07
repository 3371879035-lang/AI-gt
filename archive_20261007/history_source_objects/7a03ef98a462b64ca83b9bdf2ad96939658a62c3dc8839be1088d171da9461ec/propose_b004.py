"""B004: matched T2 context and a task-motivated representation pivot."""
import copy
from pathlib import Path
import numpy as np
import runner

ROOT=Path(__file__).resolve().parent


def main():
    feedback=runner.read(ROOT/'feedback.json')
    observed=[e['experiment_id'] for e in feedback['completed_candidates']]
    original={e['experiment_id']:e for e in runner.read(ROOT/'proposals/B002.json')['experiments']}
    folds=[];metadata=[]
    for fold in ('dev0','dev1','dev2'):
        options=list((ROOT/'data/parents/retrained_T2'/fold).glob('*/metadata.json'))
        assert len(options)==1, 'Ambiguous parent package'
        m=runner.read(options[0]);metadata.append(m)
        folds.append({'id':fold,'parent_path':str(options[0].with_name('predictions.npz'))})
    assert len({m['parent_recipe_hash'] for m in metadata})==1
    with np.load(ROOT/'data/dataset.npz',allow_pickle=False) as z:
        names=z['names'].tolist()
    fields=['total_press_diff','upper_press_diff','lower_press_diff','furnace_throat_temp','hot_air_temp',
            'coal_rate','all_quality','air_press_ratio','spout_no','coke_rate']
    pairs=[['coal_rate','all_quality'],['upper_press_diff','coke_rate'],['lower_press_diff','coke_rate']]
    definitions=[]
    for attention in (False,True):
        for steps in (0,3):
            definitions.append(('B004_T2_basis_'+('att' if attention else 'pc')+str(steps),
                'B002_att_zero_aux' if attention else 'B002_pc_zero_task3',
                {'family':'structured_basis_pc','signal_indices':[names.index(n) for n in fields],
                 'signal_pairs':[[names.index(n) for n in pair] for pair in pairs],
                 'use_attention':attention,'pc_steps':steps,'dim':8,'aux_weight':0.},
                'Replace all-field reconstruction with explicit low-order task basis and linear task heads; retain matched zero/three-step control.'))
    definitions.extend([
        ('B004_T2_full_att_control','B002_att_zero_aux',{},'Same full-field Attention recipe on actual matched T2; representation control for new basis.'),
        ('B004_T2_full_pc_control','B002_pc_zero_task3',{},'Same full-group PC recipe on actual matched T2; representation control for new basis.'),
        ('B004_T2_products','B002_pc_zero_task3',{'family':'t2_interaction','use_products':True,'pc_steps':0,'aux_weight':0.},'First honest T2-parent trial of low-rank multiplicative residuals, with exact zero-start and inner epoch selection.')
    ])
    experiments=[]
    for i,(eid,origin,change,edit) in enumerate(definitions,19):
        e=copy.deepcopy(original[origin])
        e.update(experiment_id=eid,parent_id='T2_recipe_cold_retrained_fold_local_0930',
                 parent_recipe_hash=metadata[0]['parent_recipe_hash'],folds=folds,
                 claims_scope='reused_historical_development_same_T2_recipe_parent_not_frozen_output_or_official',
                 observed_history_ids=observed,experiment_order=i,structural_edit=edit,
                 hypothesis='B002 zero-start limits harmful residuals but no stable gain; B003 high-dimensional direct splines overfit. Test a restricted task basis and matched T2 residual context, rather than increase capacity.')
        e['config'].update(change)
        experiments.append(e)
    proposal={'batch':'B004','authored_by':'Codex after completed B002/B003 and parent packages',
              'representation_selection':'Fixed from historical T2/V16 structural inputs, not current validation labels',
              'matched_controls':'zero vs three latent steps, full-field vs task basis on identical T2 parent',
              'experiments':experiments}
    path=ROOT/'proposals/B004.json'
    if path.exists():assert runner.read(path)==proposal
    else:runner.save(path,proposal)
    print(runner.queue(path))


if __name__=='__main__':main()
