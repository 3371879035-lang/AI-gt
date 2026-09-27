"""Second generation authored only after hash-bound R23 feedback review."""
import copy,importlib.util,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
STAGE=WORK/'structural_dream_20260927_r24_relation_control'
sys.path.insert(0,str(HERE));import history,replay,cycle
s=importlib.util.spec_from_file_location('_r24_research',STAGE/'research.py');r=importlib.util.module_from_spec(s);s.loader.exec_module(r)

def main():
    cycle.validate(HERE);cp=HERE/'PROPOSAL_02_r24.json';ap=HERE/'POLICY_TRIAL.json';adoption=r.read(ap);policy=replay.verify_adoption(REPO,adoption)
    prepared=[]
    for fold in ('dev0','dev1'):
        r.FOLD=fold;r.RUN=STAGE/'runs'/fold;p=r.prepare();seed=260927
        ctx=dict(baseline=p['baseline'],split=fold,seed=seed,metric='joint_wmape_score_v1',evidence_group=p['evidence_group'])
        rows,ledger=history.build_history(REPO,ctx,r.now());lp=HERE/f'R24_LEDGER_{fold}_{seed}.json';r.write(lp,ledger)
        old=r.read(WORK/f'structural_dream_20260927_r23_relations/runs/{fold}/BATCH.json')
        attention=copy.deepcopy(next(j['recipe']['base_recipe'] for j in old['jobs'] if j['id']=='relation_attention'))
        glob={**attention,'relation_mode':'global_attention'}
        aid=next(row['id'] for row in rows if row['result_path']==f'work/structural_dream_20260927_r23_relations/runs/{fold}/jobs/relation_attention/result.json')
        sid=next((row['id'] for row in rows if row['result_path']==f'work/structural_dream_20260927_r14_graph/runs/{fold}/jobs/learned_260927/result.json'),None)
        specs=[('sample_attention','relations',attention,'sample_attention','Exact R23 sample-conditioned routing parent.',None),
          ('global_attention','relations',glob,'sample_attention','Share learned relation mixing weights across samples to remove high-variance dynamic routing.',aid),
          ('support_control','support_projection',dict(graph_mode='learned',support_projection=False),'support_control','Exact original R14 learned graph control.',None),
          ('support_projected','support_projection',dict(graph_mode='learned',support_projection=True),'support_control','Remove low-order additive correction on training anchors after R23 showed capacity-driven train/validation divergence.',sid)]
        jobs=[dict(id=n,module='neural',kind='candidate',seed=seed,mechanism_control=c,hypothesis=h,parent_id=parent,
            recipe=dict(family=f,base_recipe=b)) for n,f,b,c,h,parent in specs]
        proposals=[]
        for name in ('global_attention','support_projected'):
            j=next(j for j in jobs if j['id']==name)
            proposals.append(dict(id=name,family=j['recipe']['family'],component=name,parent_id=j['parent_id'],based_on=[j['parent_id']] if j['parent_id'] else [],created_at=r.now(),
              split_role='development',uses_confirmation=False,context=ctx,hypothesis=j['hypothesis'],
              falsifier='No paired benefit versus exact local parent and current same-context Product; no promotion from training loss.',
              operations=[j['hypothesis']],batch_path=(r.RUN/'BATCH.json').relative_to(REPO).as_posix(),candidate_job_ids=[name]))
        r.write(STAGE/f'CANDIDATES_{fold}.json',jobs);r.freeze(jobs)
        path=HERE/f'R24_REQUEST_{fold}_{seed}.json'
        request=dict(schema_version=1,round_id=f'r24_{fold}_{seed}',cutoff=r.now(),proposal_budget=2,context=ctx,
            policy=policy,history=rows,proposals=proposals,resource_policy={},ledger_path=lp.relative_to(REPO).as_posix(),ledger_sha256=r.sha(lp),
            adoption_path=ap.relative_to(REPO).as_posix(),adoption_sha256=r.sha(ap),
            cycle_proposal_path=cp.relative_to(REPO).as_posix(),cycle_proposal_sha256=r.sha(cp))
        prepared.append((path,request))
    paths=[]
    for path,request in prepared:r.write(path,request);paths.append(path)
    plan=history.execute_group(REPO,paths,HERE/'runs/r24',execute=False);r.write(HERE/'R24_PLAN.json',plan)
    for fold in ('dev0','dev1'):
        run=STAGE/'runs'/fold;bp=(run/'BATCH.json').relative_to(REPO).as_posix()
        ids=sorted({j['frozen_job_id'] for p in plan['plans'] for j in p['job_provenance'] if j['batch_path']==bp})
        r.write(run/'SELECTED_JOBS.json',dict(job_ids=ids,batch_sha256=r.sha(run/'BATCH.json'),plan_sha256=r.sha(HERE/'R24_PLAN.json')))
    print([(p['context']['split'],p['selected_proposal_ids']) for p in plan['plans']])

if __name__=='__main__':main()
