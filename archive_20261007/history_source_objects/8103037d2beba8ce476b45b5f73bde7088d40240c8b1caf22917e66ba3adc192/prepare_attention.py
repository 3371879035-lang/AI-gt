"""An actual feedback-authored Attention child; not a prewritten parameter sweep."""
import importlib.util
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
STAGE=WORK/'structural_dream_20260927_r21_interaction_attention'
sys.path.insert(0,str(HERE));import history
s=importlib.util.spec_from_file_location('_r21_research',STAGE/'research.py')
r=importlib.util.module_from_spec(s);s.loader.exec_module(r)

def main():
    ex=r.read(HERE/'runs/r20/EXECUTION.json')
    if ex['status']!='completed':raise ValueError('Complete and review previous batch first')
    result=r.read(HERE/'R20_RESULTS.json')
    if len(result['details'])!=4:raise ValueError('Expected both selected mechanisms on both folds')
    created=r.now()
    r.write(HERE/'R21_DECISION.json',dict(created_at=created,
        feedback_sha256=r.sha(HERE/'R20_RESULTS.json'),
        observations={k:{j:v[j] for j in ('raw','training','delta_parent','delta_strong')} for k,v in result['details'].items()},
        historical_basis='R04 Attention helped the ordinary Product branch but did not help enhanced Product; R14/R15 Attention gains remained tiny. R20 explicit third-order term did not improve matched raw Time on either fold.',
        hypothesis='A correction can spend capacity re-learning univariate main effects. Remove those functions explicitly from the existing learned-graph Attention correction while leaving Product and graph selection unchanged.',
        change='Anchored inclusion-exclusion output projection; no extra trainable parameters. This removes constant/univariate functions, NOT already learned pair functions or statistical correlation.',
        ancestry='R14 learned_sparse_graph child; R20 is evidence informing direction, not its numerical parent.',
        allocation='Reserved Attention mechanism pilot. One proposal admitted per context, not falsely described as another competitive menu.',
        seeds=[260927,260928],folds=['dev0','dev1'],
        falsifier='No pooled same-seed parent improvement, or no strong pipeline improvement. Do not widen/deepen it to rescue the same result.',
        official_reward_used=False,test_labels_used=False))
    ap=HERE/'POLICY_ADOPTION.json';adopt=r.read(ap);paths=[]
    for fold in ('dev0','dev1'):
        r.FOLD=fold;r.RUN=STAGE/'runs'/fold;p=r.prepare();prepared=[];jobs=[]
        for seed in (260927,260928):
            ctx=dict(baseline=p['baseline'],split=fold,seed=seed,metric='joint_wmape_score_v1',evidence_group=p['evidence_group'])
            rows,ledger=history.build_history(REPO,ctx,r.now())
            lp=HERE/f'R21_LEDGER_{fold}_{seed}.json';r.write(lp,ledger)
            parent=f'work/structural_dream_20260927_r14_graph/runs/{fold}/BATCH.json::learned_{seed}'
            if parent not in {h['id'] for h in rows}:parent=None
            # R14 originally used dev0 only. Transfer the recipe, never its score.
            old=r.read(WORK/f'structural_dream_20260927_r14_graph/runs/dev0/jobs/learned_{seed}/result.json')
            control=dict(id=f'attention_control_{seed}',module='neural',kind='candidate',seed=seed,
                mechanism_control=f'attention_control_{seed}',hypothesis='Fresh exact unprojected R14 control on this fold.',
                recipe=dict(projected=False,base_recipe=old['proposal']['recipe']))
            jobs.append(control)
            job=dict(id=f'projected_attention_{seed}',module='neural',kind='candidate',seed=seed,
                mechanism_control=control['id'],parent_id=parent,
                hypothesis='Learn only anchored multivariate corrections, without univariate duplication.',
                recipe=dict(base_recipe=old['proposal']['recipe']))
            jobs.append(job)
            proposal=dict(id=f'interaction_attention_{seed}',family='learned_sparse_graph',component='anchored_interaction_output',
                parent_id=parent,based_on=[parent] if parent else [],created_at=r.now(),split_role='development',uses_confirmation=False,context=ctx,
                hypothesis=job['hypothesis'],falsifier='Pooled parent and strong-reference comparisons fail; stop mechanism without width/seed shopping.',
                operations=['project final Attention correction away from anchored constant and univariate functions'],
                batch_path=(r.RUN/'BATCH.json').relative_to(REPO).as_posix(),candidate_job_ids=[job['id']])
            prepared.append((seed,ctx,rows,lp,proposal))
        r.write(STAGE/f'CANDIDATES_{fold}.json',jobs);r.freeze(jobs)
        for seed,ctx,rows,lp,proposal in prepared:
            path=HERE/f'R21_REQUEST_{fold}_{seed}.json'
            r.write(path,dict(schema_version=1,round_id=f'r21_{fold}_{seed}',cutoff=r.now(),proposal_budget=1,context=ctx,
                policy=adopt['policy'],history=rows,proposals=[proposal],resource_policy={},
                ledger_path=lp.relative_to(REPO).as_posix(),ledger_sha256=r.sha(lp),
                adoption_path=ap.relative_to(REPO).as_posix(),adoption_sha256=r.sha(ap)))
            paths.append(path)
    plan=history.execute_group(REPO,paths,HERE/'runs/r21',execute=False);r.write(HERE/'R21_PLAN.json',plan)
    for fold in ('dev0','dev1'):
        run=STAGE/'runs'/fold;bp=(run/'BATCH.json').relative_to(REPO).as_posix()
        ids=sorted({j['frozen_job_id'] for p in plan['plans'] for j in p['job_provenance'] if j['batch_path']==bp})
        r.write(run/'SELECTED_JOBS.json',dict(job_ids=ids,batch_sha256=r.sha(run/'BATCH.json'),plan_sha256=r.sha(HERE/'R21_PLAN.json')))
    print([(p['context']['split'],p['selected_proposal_ids']) for p in plan['plans']])

if __name__=='__main__':main()
