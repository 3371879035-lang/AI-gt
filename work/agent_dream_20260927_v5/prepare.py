"""Three hypotheses compete for two proposal slots; slots are not workers."""
import importlib.util
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1];WORK=HERE.parent
STAGE=WORK/'structural_dream_20260927_r20_mechanisms'
sys.path.insert(0,str(HERE))
import history
s=importlib.util.spec_from_file_location('_r20_research',STAGE/'research.py')
r=importlib.util.module_from_spec(s);s.loader.exec_module(r)

def main():
    adoption=history.adopt_policy(REPO);ap=HERE/'POLICY_ADOPTION.json';r.write(ap,adoption)
    paths=[]
    for fold in ('dev0','dev1'):
        r.FOLD=fold;r.RUN=STAGE/'runs'/fold;p=r.prepare()
        context=dict(baseline=p['baseline'],split=fold,seed=260927,metric='joint_wmape_score_v1',evidence_group=p['evidence_group'])
        rows,ledger=history.build_history(REPO,context,r.now())
        lp=HERE/f'R20_LEDGER_{fold}.json';r.write(lp,ledger)
        def parent(stage,job):
            key=f'work/{stage}/runs/{fold}/BATCH.json::{job}'
            assert key in {h['id'] for h in rows};return key
        iron_parent=parent('structural_dream_20260927_r19b_oof_mix','iron_oof_mix')
        inverse_parent=parent('structural_dream_20260927_r17_roots','inverse_quadratic_260927')
        specs=[dict(id='pressure_triad',family='third_order_pressure_product',component='anchored_third_order',parent_id=None,
              recipe=dict(family='triad_product',base_recipe=p['baseline_recipe']['neural_recipe']),
              hypothesis='Pair channels may miss joint upper-pressure/lower-pressure/coke response. Add a centered-axis anchored third-order term, preserving the exact Product initialization.',
              falsifier='Matched raw Time does not improve on both development folds, or gain appears only in fitted training.',
              operations=['add anchored third-order pressure-pressure-coke interaction']),
          dict(id='inverse_posterior_median',family='inverse_joint_decoder',component='posterior_decision',parent_id=inverse_parent,
              recipe=dict(family='inverse_median'),
              hypothesis='The fitted inverse statistical decoder is unchanged; marginal posterior medians may suit absolute error better than its local posterior modes.',
              falsifier='No improvement against the exact inverse quadratic parent, or still far below the strong local reference.',
              operations=['replace posterior-mode decision with bounded quadrature marginal medians']),
          dict(id='iron_oof5',family='dual_target_soft_partition',component='inner_calibration_training_size',parent_id=iron_parent,
              recipe=dict(family='oof5_iron'),
              hypothesis='Five training OOF folds reduce the training-size gap between coefficient estimation and full refit relative to the three-fold Iron parent.',
              falsifier='Matched two-fold deployed Iron gain fails the three-fold parent; do not sweep more fold counts or outer weights.',
              operations=['estimate the training-only complement coefficient on larger OOF fitting subsets'])]
        created=r.now();jobs=[];proposals=[]
        for spec in specs:
            job=dict(id=spec['id'],module='neural',kind='candidate',seed=260927,mechanism_control=spec['id'],
                hypothesis=spec['hypothesis'],recipe=spec['recipe'])
            if spec['parent_id']:job['parent_id']=spec['parent_id']
            jobs.append(job)
            proposals.append({k:v for k,v in spec.items() if k!='recipe'}|dict(
                based_on=[spec['parent_id']] if spec['parent_id'] else [],created_at=created,split_role='development',
                uses_confirmation=False,context=context,batch_path=(r.RUN/'BATCH.json').relative_to(REPO).as_posix(),
                candidate_job_ids=[spec['id']]))
        r.write(STAGE/f'CANDIDATES_{fold}.json',jobs);r.freeze(jobs)
        request=dict(schema_version=1,round_id=f'r20_{fold}',cutoff=r.now(),proposal_budget=2,context=context,
            policy=adoption['policy'],history=rows,proposals=proposals,resource_policy={},
            ledger_path=lp.relative_to(REPO).as_posix(),ledger_sha256=r.sha(lp),
            adoption_path=ap.relative_to(REPO).as_posix(),adoption_sha256=r.sha(ap))
        path=HERE/f'R20_REQUEST_{fold}.json';r.write(path,request);paths.append(path)
    plan=history.execute_group(REPO,paths,HERE/'runs/r20',execute=False)
    r.write(HERE/'R20_PLAN.json',plan)
    for fold in ('dev0','dev1'):
        run=STAGE/'runs'/fold;bp=(run/'BATCH.json').relative_to(REPO).as_posix()
        ids=sorted({j['frozen_job_id'] for p in plan['plans'] for j in p['job_provenance'] if j['batch_path']==bp})
        r.write(run/'SELECTED_JOBS.json',dict(job_ids=ids,batch_sha256=r.sha(run/'BATCH.json'),plan_sha256=r.sha(HERE/'R20_PLAN.json')))
    print([(p['context']['split'],p['selected_proposal_ids']) for p in plan['plans']])

if __name__=='__main__':main()
