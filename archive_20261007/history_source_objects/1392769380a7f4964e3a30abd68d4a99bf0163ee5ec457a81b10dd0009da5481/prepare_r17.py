"""Actual new roots from R16 feedback, no automatic parameter rotation."""
import importlib.util
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
STAGE=WORK/'structural_dream_20260927_r17_roots'
sys.path.insert(0,str(STAGE))
s=importlib.util.spec_from_file_location('_r17research',STAGE/'research.py')
r=importlib.util.module_from_spec(s);s.loader.exec_module(r)

def main():
    decision=dict(created_at=r.now(),scope='Actual menu/target allocation change, not proof of improved replay utility',
        evidence={str(p.relative_to(REPO)):r.sha(p) for p in [
            WORK/'agent_dream_20260927_v3/REPORT.md',WORK/'agent_dream_20260927_v3/R16_RESULTS.json',
            WORK/'agent_dream_20260927_v2/REPORT.md',WORK/'mechanism_grammar_replay_20260924/REPORT.md',
            WORK/'structural_dream_20260927_r06_exact/README.md',WORK/'structural_dream_20260927/joint.py']},
        cooled_families=['Product_Time_frozen_residual','learned_sparse_graph','conditional_Product_readout','output_link'],
        rejected_before_training=[dict(proposal='generic_learned_projection',reason='Historical report already records 51 recipes; no distinct supervised operator identified'),
            dict(proposal='freeze_Product_add_hidden_conditional_head',reason='Related R06-R09 residual line; insufficient departure after repeated failures')],
        selected_families=['dual_target_soft_partition','inverse_joint_decoder'],
        deployment='Direct joint outputs plus preregistered target-isolated replacements; no optimized weights',
        no_official_reward=True,no_test_data=True,no_rl=True)
    r.write(HERE/'R17_DECISION.json',decision)
    for fold in ('dev0','dev1'):
        r.FOLD=fold;r.RUN=STAGE/'runs'/fold;p=r.prepare();created=r.now();jobs=[]
        for seed in (260927,260928):
            for shared in (False,True):
                name='tree_shared' if shared else 'tree_separate'
                jobs.append(dict(id=f'{name}_{seed}',module='neural',kind='candidate',seed=seed,
                    mechanism_control=f'tree_separate_{seed}',
                    hypothesis='Learn shared versus target-specific oblique partitions from all inputs, without a champion backbone.',
                    recipe=dict(family='soft_tree',shared=shared)))
        for degree in (1,2):
            name='inverse_linear' if degree==1 else 'inverse_quadratic'
            jobs.append(dict(id=f'{name}_260927',module='neural',kind='candidate',seed=260927,
                mechanism_control='inverse_linear_260927',
                hypothesis='A nonlinear target-to-feature decoder may recover a joint low-dimensional target relation from features.',
                recipe=dict(family='inverse',degree=degree)))
        r.write(STAGE/f'CANDIDATES_{fold}.json',jobs);r.freeze(jobs)
        for seed in (260927,260928):
            context=dict(baseline=p['baseline'],split=fold,seed=seed,metric='joint_wmape_score_v1',evidence_group=p['evidence_group'])
            old=WORK/'structural_dream_20260927_r16_conditional/runs'/fold
            feedback=r.read(old/'FEEDBACK.json');history=[]
            for row in feedback['rows']:
                path=old/'jobs'/row['id']/'result.json';z=r.read(path);j=z['proposal']
                if j['seed']!=seed:continue
                d=z['active_target_diagnostics']
                history.append(dict(id=j['id'],status='completed',split_role='development',context=context,
                    family='conditional_Product',component=j['id'],parent_id=None,mechanism_control=j['mechanism_control'],
                    created_at=j['frozen_at'],completed_at=z['completed_at'],delta=row['signed_delta_score'],
                    gap=50*(d['evaluation_wmape']-d['training_wmape']),seconds=z['seconds'],
                    result_path=path.relative_to(REPO).as_posix(),result_sha256=r.sha(path)))
            definitions=[('soft_partitions','dual_target_soft_partition',[f'tree_shared_{seed}'],
                'Time-only champion descendants did not transfer; learn all-input shared partitions and both outputs directly.',
                ['learn differentiable oblique leaf routing','share versus separate target partitions'])]
            if seed==260927:
                definitions.append(('inverse_decoder','inverse_joint_decoder',['inverse_quadratic_260927'],
                    'Test an inverse target-feature statistical relation rather than direct champion corrections.',
                    ['fit target-to-feature quadratic decoder with training covariance','infer two unknown targets by regularized reconstruction']))
            props=[dict(id=f'{name}_{seed}',family=family,component=name,parent_id=None,
                based_on=[h['id'] for h in history],created_at=created,split_role='development',uses_confirmation=False,
                context=context,hypothesis=hypothesis,
                falsifier='Does not improve same-local strong reference in joint or target-isolated contribution after two frozen folds.',
                operations=ops,batch_path=(r.RUN/'BATCH.json').relative_to(REPO).as_posix(),candidate_job_ids=ids)
                for name,family,ids,hypothesis,ops in definitions]
            r.write(HERE/f'R17_REQUEST_{fold}_{seed}.json',dict(schema_version=1,round_id=f'r17_{fold}_{seed}',
                cutoff=r.now(),proposal_budget=len(props),context=context,
                policy=dict(id='v2_lineage_causal',stall_patience=2,edit_budget=2,protected_novel_slots=1),
                history=history,proposals=props,resource_policy={}))
    print('Frozen16 jobs: 8 tree fits + 4 deterministic inverse fits + 4 references.')

if __name__=='__main__':main()
