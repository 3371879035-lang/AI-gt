"""Feedback-driven teacher initialization and robust historical structure."""
import copy
from pathlib import Path
import runner

ROOT=Path(__file__).resolve().parent

def main():
    f=runner.read(ROOT/'feedback.json')
    prior={e['experiment_id']:e for e in runner.read(ROOT/'proposals/B005.json')['experiments']}
    definitions=[
        ('B006_teacher_basis_pc0','B005_direct_basis_pc0',False),
        ('B006_teacher_basis_pc3','B005_direct_basis_pc3',False),
        ('B006_teacher_basis_att0','B005_direct_basis_att0',False),
        ('B006_teacher_basis_att3','B005_direct_basis_att3',False),
        ('B006_teacher_only_pc3','B005_direct_basis_pc3',True),
        ('B006_teacher_only_att3','B005_direct_basis_att3',True),
    ]
    observed=[c['experiment_id'] for c in f['completed_candidates']];experiments=[]
    for i,(eid,origin,teacher_only) in enumerate(definitions,32):
        e=copy.deepcopy(prior[origin]);e['experiment_id']=eid
        e['config'].update(teacher_pretrain=True,max_distill_epochs=600,teacher_anchor_weight=.01,
                           max_epochs=0 if teacher_only else 400,patience=70)
        e.update(observed_history_ids=observed,experiment_order=i,priority=1,
                 hypothesis='B005 same-weight latent updates improve direct-target inference, but full models still generalize worse than T2. Initialize the complete target function by training-only OOF teacher predictions before supervised fine tuning, with matched teacher-only and zero/three-step controls.',
                 structural_edit='Two-stage OOF-teacher function learning followed by label refinement with a fixed teacher anchor; inner stages chosen separately, fixed outer refit.',
                 mechanism_parent_experiment=origin)
        experiments.append(e)
    for i,loss in enumerate(('squared','huber'),38):
        e=copy.deepcopy(prior['B005_direct_basis_pc3'])
        e.update(experiment_id='B006_original_spline_'+loss,entrypoint='alternative_worker.py',seeds=[26093001],family='robust_log_spline',
                 config={'family':'robust_log_spline','loss':loss},observed_history_ids=observed,experiment_order=i,priority=0,
                 hypothesis='Direct neural and orthogonal raw-Time tensor origins lost; preserve the successful historical spline function class and original penalty geometry, changing only robust fitting of unusually large training residuals.',
                 structural_edit='Historical log-Time tensor spline basis with squared control or training-only Huber IRLS; no orthogonalization and no deployment rescaling.')
        experiments.append(e)
    proposal={'batch':'B006','authored_by':'Codex from observed B005 failure and within-checkpoint PC evidence',
              'evidence':str(ROOT/'REVIEW_B005.json'),'policy':str(ROOT/'POLICY_EDIT_B006.json'),
              'teacher_boundary':'Only existing official-train OOF predictions and inner parent validation predictions; no external pretrained weights or official test labels.',
              'deterministic_controls':'Spline solvers have one recorded seed; no duplicate-seed independence claim.',
              'experiments':experiments}
    p=ROOT/'proposals/B006.json'
    if p.exists():assert runner.read(p)==proposal
    else:runner.save(p,proposal)
    print(runner.queue(p))

if __name__=='__main__':main()
