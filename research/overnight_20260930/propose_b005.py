"""Pivot the learning role after weak matched-T2 residual evidence."""
import copy
from pathlib import Path
import runner

ROOT=Path(__file__).resolve().parent

def main():
    f=runner.read(ROOT/'feedback.json')
    prior={e['experiment_id']:e for e in runner.read(ROOT/'proposals/B004.json')['experiments']}
    definitions=[
        ('B005_direct_basis_pc0','B004_T2_basis_pc0'),
        ('B005_direct_basis_pc3','B004_T2_basis_pc3'),
        ('B005_direct_basis_att0','B004_T2_basis_att0'),
        ('B005_direct_basis_att3','B004_T2_basis_att3'),
        ('B005_direct_full_pc','B004_T2_full_pc_control'),
        ('B005_direct_full_att','B004_T2_full_att_control'),
    ]
    experiments=[]
    for i,(eid,origin) in enumerate(definitions,26):
        e=copy.deepcopy(prior[origin]);e['experiment_id']=eid
        e['config'].update(learning_role='direct_time',residual_offset='mean',zero_init_output=True,
                           max_epochs=800,eval_every=10,min_epochs=80,patience=70,aux_weight=0.)
        if e['config']['family']=='structured_basis_pc' and e['config'].get('use_attention'):
            e['config']['family']='structured_basis_attention_pc'
        e['family']=e['config']['family']
        e['observed_history_ids']=[c['experiment_id'] for c in f['completed_candidates']]
        e['experiment_order']=i
        e['hypothesis']='B004 matched-T2 residual corrections have weak outer alignment and inconsistent seeds. Learn the complete Time function with the same task-motivated inference mechanism, excluding parent Time from fitting; test whether residual-only learning is the bottleneck.'
        e['structural_edit']='Change model learning role from cross-fitted residual to full raw Time; retain zero/three-step and Attention controls, Iron inherited only for scoring.'
        e['mechanism_parent_experiment']=origin
        experiments.append(e)
    path=ROOT/'proposals/B005.json'
    proposal={'batch':'B005','authored_by':'Codex research model after actual B004 feedback and curves',
              'evidence':str(ROOT/'REVIEW_B004.json'),'policy_edit':str(ROOT/'POLICY_EDIT_B005.json'),
              'full_target_schedule_reason':'Convergence budget for a different complete-target learning task; epochs selected only on inner data.',
              'experiments':experiments}
    if path.exists():assert runner.read(path)==proposal
    else:runner.save(path,proposal)
    print(runner.queue(path))

if __name__=='__main__':main()
