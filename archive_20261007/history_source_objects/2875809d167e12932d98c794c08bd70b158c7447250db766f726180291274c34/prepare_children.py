"""Research-agent decisions after reading R12 actual feedback and curves.

No fixed mutation loop: this file records one authored response to R12.
"""
import importlib.util
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]
ROOT=HERE.parent/'structural_dream_20260927_r13_children'
PARENT=HERE.parent/'structural_dream_20260927_r12_roots/runs/dev0'
sys.path.insert(0,str(ROOT))
spec=importlib.util.spec_from_file_location('child_research',ROOT/'research.py')
r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)


def main():
    feedback=r.read(PARENT/'FEEDBACK.json')
    if feedback['status']!='completed':raise ValueError('Parent feedback incomplete')
    p=r.prepare();context=dict(baseline=p['baseline'],split='dev0',seed=260927,
        metric='joint_wmape_score_v1',evidence_group=p['evidence_group'])
    history=[]
    for row in feedback['rows']:
        path=PARENT/'jobs'/row['id']/'result.json';result=r.read(path);job=result['proposal']
        diag=result['active_target_diagnostics']
        history.append(dict(id=row['id'],status='completed',split_role='development',context=context,
            family=job['module'],component=row['id'],parent_id=None,created_at=job['frozen_at'],
            completed_at=result['completed_at'],delta=row['signed_delta_score'],
            gap=50*(diag['evaluation_wmape']-diag['training_wmape']),seconds=result['seconds'],
            result_path=path.relative_to(REPO).as_posix(),result_sha256=r.sha(path)))
    created=r.now();candidates=[];proposals=[]
    mem_recipe=dict(role_count=6,main_recipe=p['baseline_recipe']['neural_recipe'])
    for ident,attn in [('memory_six_distance',False),('memory_six_attention',True)]:
        candidates.append(dict(id=ident,module='memory',recipe={**mem_recipe,'attention':attn},seed=260927,
            kind='candidate',parent_id='memory_attention',mechanism_control='memory_six_distance',
            hypothesis='Larger disjoint teachers reduce residual-transfer mismatch; role bank size also changes, so improvement is not solely attributed to teacher size'))
    for ident,pre,shuffled in [('skip_random_iron',False,False),('skip_pretrain_iron',True,False),('skip_shuffled_iron',True,True)]:
        candidates.append(dict(id=ident,module='masked',recipe=dict(target_scope='iron',linear_skip=True,
            pretrain=pre,shuffle_pretrain=shuffled),seed=260927,kind='candidate',parent_id='masked_pretrain_iron',
            mechanism_control='skip_random_iron',hypothesis='Direct simple effects relieve the shared encoder; shuffled-column control tests whether relational pretraining is useful'))
    definitions=[('larger_teacher_memory','memory','memory_attention',['memory_six_attention'],
                  ['change teacher/bank/query allocation'], 'Memory inner improvement reversed on outer dev; more epochs enlarged the gap'),
                 ('skip_and_reconstruction_control','masked','masked_pretrain_iron',['skip_pretrain_iron','skip_shuffled_iron'],
                  ['add direct linear path','shuffle-column pretraining control'], 'Reconstruction improved but transfer is weak; Iron paired gain is small and absolute model is substantially worse')]
    for ident,family,parent,ids,ops,observation in definitions:
        proposals.append(dict(id=ident,family=family,component=ident,parent_id=parent,based_on=[parent],
            created_at=created,split_role='development',uses_confirmation=False,
            hypothesis=observation, falsifier='No mechanism/control gain or widened inner-versus-outer reversal; stop this mechanism after measured review, do not widen it',
            operations=ops,new_component=True,consecutive_mechanism_failures=1,context=context,
            batch_path=(ROOT/'runs/dev0/BATCH.json').relative_to(REPO).as_posix(),candidate_job_ids=ids))
    decision=dict(created_at=created,parent_feedback_sha256=r.sha(PARENT/'FEEDBACK.json'),
        observation='R12 memory outer -0.0023845 and growing inner gap; masked Iron +0.0250217 versus weak control but -0.5966214 versus incumbent; Time pretraining not improved',
        actions=definitions,stopped=['Masked Time pretraining expansion without a target-relevant mechanism'],
        limitations=['Same reused dev0: adaptive mechanism search, not independent confirmation',
                     'No claim that policy0 evolved or that fixed-tree replay invents proposals',
                     'Neither child is approved for submission; official receipts are excluded from search rewards'])
    r.write(HERE/'R12_RESEARCH_DECISION.json',decision);r.write(ROOT/'CANDIDATES.json',candidates)
    r.freeze(candidates)
    old=r.read(HERE/'R12_REQUEST.json')
    request=dict(schema_version=1,round_id='r13_dev0',cutoff=r.now(),proposal_budget=2,context=context,
        policy=old['policy'],history=history,proposals=proposals,resource_policy=old['resource_policy'])
    r.write(HERE/'R13_REQUEST.json',request)
    print('Frozen 5 mechanism jobs and 2 historical reference jobs from measured R12 feedback.')


if __name__=='__main__':main()
