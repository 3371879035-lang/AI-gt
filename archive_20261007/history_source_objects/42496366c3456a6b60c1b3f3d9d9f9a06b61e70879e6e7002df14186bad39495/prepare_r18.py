"""A child generated after actual R17 completion, with exact parent replay."""
import importlib.util
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
STAGE=WORK/'structural_dream_20260927_r18_local_leaves'
sys.path.insert(0,str(STAGE))
s=importlib.util.spec_from_file_location('_r18research',STAGE/'research.py')
r=importlib.util.module_from_spec(s);s.loader.exec_module(r)

def main():
    exe=r.read(HERE/'runs/r17/EXECUTION.json')
    if exe['status']!='completed':raise ValueError('Read a completed parent generation first')
    for k,h in exe['input_sha256'].items():
        if r.sha(REPO/k)!=h:raise ValueError('Parent input changed')
    observations=[]
    for fold in ('dev0','dev1'):
        run=WORK/'structural_dream_20260927_r17_roots/runs'/fold
        for seed in (260927,260928):
            for mode in ('tree_shared','tree_separate'):
                d=r.read(run/'jobs'/f'{mode}_{seed}'/'result.json')
                observations.append(dict(fold=fold,id=d['id'],train=d['fitted_training_metrics'],
                    validation=d['raw_metrics'],selected_epochs=d['learner']['selected_epochs'],
                    inner_last=d['learner']['inner']['curve'][-1],sha256=r.sha(run/'jobs'/d['id']/'result.json')))
    created=r.now()
    r.write(HERE/'R18_DECISION.json',dict(created_at=created,observations=observations,
        hypothesis='Constant leaves plus a global affine skip may approximate continuous within-region response inefficiently. Test local slopes in the existing split coordinates.',
        limits='Training/validation gaps also exist. This is a falsifiable representation hypothesis, not a claim of pure underfitting or solved overfitting.',
        change='Zero-initialized per-leaf slopes on the three learned split coordinates; same separate partitions, optimizer and stopping budget.',
        control='Byte-equivalent original R17 constant-leaf function when the new branch is disabled.',
        stopped_family='Inverse quadratic improves its weak linear control but remains far below the strong reference; no expansion now.',
        selection='Evaluate both preregistered folds and both seeds, joint and target-isolated. No favorable seed choice or blending fit.',
        official_reward_used=False,no_rl=True))
    for fold in ('dev0','dev1'):
        r.FOLD=fold;r.RUN=STAGE/'runs'/fold;p=r.prepare();jobs=[]
        for seed in (260927,260928):
            for affine in (False,True):
                name='local_slopes' if affine else 'constant_control'
                jobs.append(dict(id=f'{name}_{seed}',module='neural',kind='candidate',seed=seed,
                    mechanism_control=f'constant_control_{seed}',
                    parent_id=f'tree_separate_{seed}' if affine else None,
                    hypothesis='Continuous leaves in learned split coordinates, independently fitted dual targets.',
                    recipe=dict(family='soft_tree',shared=False,leaf_affine=affine)))
        r.write(STAGE/f'CANDIDATES_{fold}.json',jobs);r.freeze(jobs)
        for seed in (260927,260928):
            context=dict(baseline=p['baseline'],split=fold,seed=seed,metric='joint_wmape_score_v1',evidence_group=p['evidence_group'])
            old=WORK/'structural_dream_20260927_r17_roots/runs'/fold;feedback=r.read(old/'FEEDBACK.json');history=[]
            for row in feedback['rows']:
                path=old/'jobs'/row['id']/'result.json';z=r.read(path);j=z['proposal']
                if j['seed']!=seed:continue
                d=z['active_target_diagnostics']
                history.append(dict(id=j['id'],status='completed',split_role='development',context=context,
                    family='dual_target_soft_partition' if j['recipe']['family']=='soft_tree' else 'inverse_joint_decoder',
                    component=j['id'],parent_id=None,mechanism_control=j['mechanism_control'],
                    created_at=j['frozen_at'],completed_at=z['completed_at'],delta=row['signed_delta_score'],
                    gap=50*(d['evaluation_wmape']-d['training_wmape']),seconds=z['seconds'],
                    result_path=path.relative_to(REPO).as_posix(),result_sha256=r.sha(path)))
            proposal=dict(id=f'local_continuous_leaves_{seed}',family='dual_target_soft_partition',component='local_affine_leaf',
                parent_id=f'tree_separate_{seed}',based_on=[h['id'] for h in history if h['family']=='dual_target_soft_partition'],
                created_at=created,split_role='development',uses_confirmation=False,context=context,
                hypothesis='Differentiate within-region response from routing: independent continuous leaf slopes replace piecewise constants.',
                falsifier='Improvement limited to training or weak parent, failing pooled strong-reference target comparison.',
                operations=['learn local slopes in existing split coordinates'],
                batch_path=(r.RUN/'BATCH.json').relative_to(REPO).as_posix(),candidate_job_ids=[f'local_slopes_{seed}'])
            r.write(HERE/f'R18_REQUEST_{fold}_{seed}.json',dict(schema_version=1,round_id=f'r18_{fold}_{seed}',cutoff=r.now(),
                proposal_budget=1,context=context,policy=dict(id='v2_lineage_causal',stall_patience=2,edit_budget=2,protected_novel_slots=1),
                history=history,proposals=[proposal],resource_policy={}))
    print('Frozen12 jobs: 4 real children, 4 exact parent controls, 4 reference fits.')

if __name__=='__main__':main()
