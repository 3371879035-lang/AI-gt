"""Freeze the two objective ablations after nested teacher cache completion."""
import importlib.util
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
STAGE=WORK/'structural_dream_20260927_r22_deployment_loss'
sys.path.insert(0,str(HERE));import history
s=importlib.util.spec_from_file_location('_r22_research',STAGE/'research.py')
r=importlib.util.module_from_spec(s);s.loader.exec_module(r)

def main():
    import teacher
    data,names=teacher.read_data(REPO)
    adoption=history.adopt_policy(REPO);ap=HERE/'POLICY_ADOPTION.json';r.write(ap,adoption)
    old=WORK/'agent_dream_20260927_v5/R21_RESULTS.json'
    r.write(HERE/'R22_DECISION.json',dict(created_at=r.now(),feedback_sha256=r.sha(old),
        preplan_sha256=r.sha(HERE/'PREPLAN.md'),
        hypothesis='Expert loss need not minimize the fixed MDV2 mixture error.',
        prior_outcome=r.read(old)['delta_strong'],
        allocation='Reserved controlled ablation of stopping versus training objective, not parameter rotation or policy-evolution evidence.',
        falsifier='No matched pooled deployment improvement; fitted training improvement alone is insufficient.',
        official_reward_used=False,confirmation_used=False))
    paths=[]
    for fold in ('dev0','dev1'):
        r.FOLD=fold;r.RUN=STAGE/'runs'/fold;p=r.prepare();jobs=[];prepared=[]
        for seed in (260927,260928):
            train=data.iloc[p['fold']['train']]
            teacher.load_pack(REPO,fold,seed,train[names].to_numpy(float),train[teacher.TARGETS].to_numpy(float),names)
            ctx=dict(baseline=p['baseline'],split=fold,seed=seed,metric='joint_wmape_score_v1',evidence_group=p['evidence_group'])
            rows,ledger=history.build_history(REPO,ctx,r.now());lp=HERE/f'R22_LEDGER_{fold}_{seed}.json';r.write(lp,ledger)
            proposals=[]
            for mode in ('stop_only','blend_loss'):
                name=f'{mode}_{seed}'
                hypothesis=('Select the unchanged expert trajectory using mixture MAE.' if mode=='stop_only' else 'Optimize the fixed deployment mixture directly with training-only OOF teachers.')
                jobs.append(dict(id=name,module='neural',kind='candidate',seed=seed,
                    mechanism_control=f'stop_only_{seed}',hypothesis=hypothesis,
                    recipe=dict(mode=mode,fold=fold,base_recipe=p['baseline_recipe']['neural_recipe'])))
                proposals.append(dict(id=name,family='deployment_objective',component=mode,parent_id=None,based_on=[],
                    created_at=r.now(),split_role='development',uses_confirmation=False,context=ctx,
                    hypothesis=hypothesis,falsifier='No pooled gain versus same-seed and seed-averaged Product; stop rather than sweep mixture weights.',
                    operations=['replace inner epoch-selection objective with fixed mixture MAE']+(['replace gradient objective with fixed mixture MAE'] if mode=='blend_loss' else []),
                    batch_path=(r.RUN/'BATCH.json').relative_to(REPO).as_posix(),candidate_job_ids=[name]))
            prepared.append((seed,ctx,rows,lp,proposals))
        r.write(STAGE/f'CANDIDATES_{fold}.json',jobs);r.freeze(jobs)
        for seed,ctx,rows,lp,proposals in prepared:
            path=HERE/f'R22_REQUEST_{fold}_{seed}.json'
            r.write(path,dict(schema_version=1,round_id=f'r22_{fold}_{seed}',cutoff=r.now(),proposal_budget=2,context=ctx,
                policy=adoption['policy'],history=rows,proposals=proposals,resource_policy={},
                ledger_path=lp.relative_to(REPO).as_posix(),ledger_sha256=r.sha(lp),
                adoption_path=ap.relative_to(REPO).as_posix(),adoption_sha256=r.sha(ap)))
            paths.append(path)
    plan=history.execute_group(REPO,paths,HERE/'runs/r22',execute=False);r.write(HERE/'R22_PLAN.json',plan)
    for fold in ('dev0','dev1'):
        run=STAGE/'runs'/fold;bp=(run/'BATCH.json').relative_to(REPO).as_posix()
        ids=sorted({j['frozen_job_id'] for p in plan['plans'] for j in p['job_provenance'] if j['batch_path']==bp})
        r.write(run/'SELECTED_JOBS.json',dict(job_ids=ids,batch_sha256=r.sha(run/'BATCH.json'),plan_sha256=r.sha(HERE/'R22_PLAN.json')))
    print([(p['context']['split'],p['selected_proposal_ids']) for p in plan['plans']])

if __name__=='__main__':main()
