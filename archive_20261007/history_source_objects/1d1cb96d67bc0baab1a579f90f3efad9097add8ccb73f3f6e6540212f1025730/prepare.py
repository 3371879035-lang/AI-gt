"""Freeze one evidence-driven menu, before observing any candidate result."""
import copy
import importlib.util
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
STAGE=WORK/'structural_dream_20260927_r23_relations'
sys.path.insert(0,str(HERE));import history,replay,cycle
s=importlib.util.spec_from_file_location('_r23_research',STAGE/'research.py');r=importlib.util.module_from_spec(s);s.loader.exec_module(r)

def main():
    ap=HERE/'POLICY_TRIAL.json';adoption=r.read(ap);policy=replay.verify_adoption(REPO,adoption)
    cycle.start(HERE)
    run_dirs=[str((STAGE/'runs'/f).resolve()) for f in ('dev0','dev1')]
    cycle.propose(HERE,'r23',dict(question='Do omitted relational inputs, relation-vector Attention, or an independent competitive-region model recover reusable signal?',
        operations=['retain factor identity and disparity in relationship tokens','learn competing affine regions independently of Product and MDV2'],
        run_dirs=run_dirs,feedback_paths=[str(Path(d)/'FEEDBACK.json') for d in run_dirs],
        diagnosis_sha256=r.sha(HERE/'DIAGNOSIS.json'),exposure='Reused development; feature hypotheses combine overlapping outer training subsets; no fresh confirmation claim'),{})
    cp=HERE/'PROPOSAL_01_r23.json'
    prepared_all=[]
    for fold in ('dev0','dev1'):
        r.FOLD=fold;r.RUN=STAGE/'runs'/fold;p=r.prepare();seed=260927
        ctx=dict(baseline=p['baseline'],split=fold,seed=seed,metric='joint_wmape_score_v1',evidence_group=p['evidence_group'])
        rows,ledger=history.build_history(REPO,ctx,r.now());lp=HERE/f'R23_LEDGER_{fold}_{seed}.json';r.write(lp,ledger)
        original=copy.deepcopy(p['baseline_recipe']['neural_recipe'])
        expanded=copy.deepcopy(original);expanded['input_features'] += ['furnace_top_temp_avg','pig','consumption','fuel_rate']
        relational=copy.deepcopy(expanded);relational['pair_names'] += [['furnace_top_temp_avg','furnace_throat_temp'],['pig','consumption'],['hot_air_temp','fuel_rate']]
        relational.update(relation_mode='vector_sum',relation_pair_count=3)
        attention={**relational,'relation_mode':'vector_attention'}
        specs=[
          ('product_control','relations',original,'product_control','Exact same-seed Product control for recorded mechanism ancestry.'),
          ('expanded_inputs','relations',expanded,'product_control','Add four omitted inputs while keeping the original three pair channels.'),
          ('relation_sum','relations',relational,'expanded_inputs','Preserve identities and disparity of three omitted relations without cross-pair Attention.'),
          ('relation_attention','relations',attention,'relation_sum','Cross-pair Attention can combine conditional relations beyond their additive sum.'),
          ('affine_control','max_affine',dict(pieces=1),'affine_control','Training-median initialized affine-log independent control.'),
          ('max_affine','max_affine',dict(pieces=8),'affine_control','Independent competitive affine regions can fit regimes without tree or Product anchors.'),
          ('support_control','support_projection',dict(graph_mode='learned',support_projection=False),'support_control','Unchanged learned sparse graph control.'),
          ('support_projected','support_projection',dict(graph_mode='learned',support_projection=True),'support_control','Remove low-order additive correction on training anchors to reduce duplication of the Product parent.')]
        jobs=[dict(id=n,module='neural',kind='candidate',seed=seed,mechanism_control=c,hypothesis=h,
                   recipe=dict(family=f,base_recipe=b)) for n,f,b,c,h in specs]
        proposals=[]
        selected_menu=['relation_sum','relation_attention','max_affine','support_projected']
        for name in selected_menu:
            j=next(j for j in jobs if j['id']==name)
            proposals.append(dict(id=name,family=j['recipe']['family'],component=name,parent_id=None,based_on=[],created_at=r.now(),
              split_role='development',uses_confirmation=False,context=ctx,hypothesis=j['hypothesis'],
              falsifier='No gain against matched mechanism control and local Product deployment, or train-only gain without evaluation gain.',
              operations=[j['hypothesis']],batch_path=(r.RUN/'BATCH.json').relative_to(REPO).as_posix(),candidate_job_ids=[name]))
        r.write(STAGE/f'CANDIDATES_{fold}.json',jobs);r.freeze(jobs)
        path=HERE/f'R23_REQUEST_{fold}_{seed}.json'
        request=dict(schema_version=1,round_id=f'r23_{fold}_{seed}',cutoff=r.now(),proposal_budget=3,context=ctx,
            policy=policy,history=rows,proposals=proposals,resource_policy={},ledger_path=lp.relative_to(REPO).as_posix(),ledger_sha256=r.sha(lp),
            adoption_path=ap.relative_to(REPO).as_posix(),adoption_sha256=r.sha(ap),
            cycle_proposal_path=cp.relative_to(REPO).as_posix(),cycle_proposal_sha256=r.sha(cp))
        prepared_all.append((path,request))
    paths=[]
    for path,request in prepared_all:r.write(path,request);paths.append(path)
    plan=history.execute_group(REPO,paths,HERE/'runs/r23',execute=False);r.write(HERE/'R23_PLAN.json',plan)
    for fold in ('dev0','dev1'):
        run=STAGE/'runs'/fold;bp=(run/'BATCH.json').relative_to(REPO).as_posix()
        ids=sorted({j['frozen_job_id'] for p in plan['plans'] for j in p['job_provenance'] if j['batch_path']==bp})
        r.write(run/'SELECTED_JOBS.json',dict(job_ids=ids,batch_sha256=r.sha(run/'BATCH.json'),plan_sha256=r.sha(HERE/'R23_PLAN.json')))
    print([(p['context']['split'],p['selected_proposal_ids']) for p in plan['plans']])

if __name__=='__main__':main()
