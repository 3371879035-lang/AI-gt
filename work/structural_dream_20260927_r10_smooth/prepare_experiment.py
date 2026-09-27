"""Record proposals after actual prior feedback; execute no training here."""
from pathlib import Path
import json
import importlib.util
import shutil

HERE=Path(__file__).resolve().parent
WORK=HERE.parent

def main():
    for name in ('research.py','review_policy.py','resource_scheduler.py','.gitignore'):
        shutil.copyfile(WORK/'structural_dream_20260927_r09_verify'/name,HERE/name)
    p=HERE/'research.py';s=p.read_text('utf8')
    s=s.replace("    paths += [HERE.parent/'structural_dream_20260927_r07_crossfit'/n for n in ('neural.py','distribution.py')]\n",'')
    s=s.replace("    paths += [HERE.parent/'structural_dream_20260927_r08_honest/neural.py', HERE.parent/'feedback_dream_20260927/composition.py']\n",'')
    s=s.replace("    sources = {s.relative_to(REPO).as_posix(): sha(s) for s in paths}","    paths += list((HERE/'tests').glob('*.py'))\n    sources = {s.relative_to(REPO).as_posix(): sha(s) for s in paths}")
    p.write_text(s,'utf8',newline='\n')
    spec=importlib.util.spec_from_file_location('controller',WORK/'feedback_dream_20260927/controller.py')
    c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c)
    policy=c.read(WORK/'feedback_dream_20260927/POLICY_V3.json')
    history=c.read(WORK/'feedback_dream_20260927/HISTORY_V3.json')
    proposal=dict(id='joint_convex_smooth_functions',family='joint_convex_spline',component='function_basis_and_loss',
        created_at=c.now(),parent_id=None,based_on=[],split_role='development',uses_confirmation=False,
        hypothesis='Jointly estimate smooth main and pair functions instead of deep residual correction; tensor coordinates can distinguish equal-product inputs while curvature penalty controls function complexity.',
        falsifier='Tensor/absolute candidates fail matched product/squared controls across local folds, or numerical optimization is incomplete.',
        operations=['replace iterative neural function representation by jointly fitted spline coordinates',
                    'compare squared with smooth absolute objective using identical curvature penalty'],
        new_component=True,consecutive_mechanism_failures=3,
        historical_inputs={str(WORK/'feedback_dream_20260927/FINAL_DECISION.json'):c.sha(WORK/'feedback_dream_20260927/FINAL_DECISION.json')},
        constraints=['No confirmation scoring during proposal/selection','Same historical development folds and paired seeds',
            'No official score rewards','Do not equate independent-origin candidates with causal children of Attention'])
    c.write(HERE/'PROPOSAL.json',proposal)
    c.write(HERE/'POLICY_DECISION.json',c.rank_proposals([proposal],history,policy,1))
    jobs=[]
    for seed in (260927,260928):
        for representation in ('product','tensor'):
            for loss in ('squared','smooth_absolute'):
                prefix=representation+'_'+loss
                control=('product_'+loss) if representation=='tensor' else 'product_squared'
                jobs.append(dict(id=prefix+'_s'+str(seed),module='neural',seed=seed,kind='candidate',parent_id=None,
                    mechanism_control=control+'_s'+str(seed),hypothesis=proposal['hypothesis'],
                    recipe=dict(target_scope='time',representation=representation,loss=loss)))
    c.write(HERE/'CANDIDATES.json',jobs)
    c.write(HERE/'PROTECTED_ARTIFACTS.json',dict(official=c.sha(WORK.parent/'CURRENT_BEST.json'),
        zip=c.sha(WORK/'structural_dream_20260927_r04_submission/submission/求放过_AugmentedSparseJoint_322_submission.zip')))

if __name__=='__main__':main()
