"""Generate output-coordinate experiment from completed raw-coordinate feedback."""
from pathlib import Path
import importlib.util

HERE=Path(__file__).resolve().parent;WORK=HERE.parent
s=importlib.util.spec_from_file_location('c',WORK/'feedback_dream_20260927/controller.py');c=importlib.util.module_from_spec(s);s.loader.exec_module(c)

def main():
    parent=WORK/'structural_dream_20260927_r10b_smooth';base=WORK/'structural_dream_20260927_r11_logsmooth'
    review=c.read(parent/'POOLED_REVIEW.json');history=c.read(HERE/'HISTORY_R10.json')
    policy=c.read(HERE/'POLICY_REPLAY_R10.json')['chosen']
    ancestors=[n['id'] for n in history if n['id'].startswith(parent.name+'/') and 'smooth_absolute_s' in n['id']]
    proposal=dict(id='multiplicative_smooth_functions',family='joint_log_spline',component='output_coordinate',
        created_at=c.now(),parent_id=ancestors[0],based_on=ancestors,split_role='development',uses_confirmation=False,
        hypothesis='Raw additive splines underfit even training rows. Restore multiplicative relationships through exponentiated additive/pair functions; evaluate train-label weighted log loss as a local raw-MAE approximation.',
        falsifier='Log-coordinate models fail to improve both fitted error and same-row development over raw counterparts, or remain weaker than the historical local reference.',
        operations=['replace raw additive output by exponential of additive log output',
                    'compare uniform log absolute loss with fixed training-label weighted log absolute loss'],
        new_component=True,consecutive_mechanism_failures=1,
        parent_review_sha256=c.sha(parent/'POOLED_REVIEW.json'),
        parent_results=[r for r in review['rows'] if r['id'].endswith('_two_seed')],
        protected_boundaries=['No competition test features or labels','No historical confirmation evaluation',
            'No external API or RL','No smoothing-grid enlargement using development outcomes'])
    c.write(base/'PROPOSAL.json',proposal);c.write(base/'POLICY_DECISION.json',c.rank_proposals([proposal],history,policy,1))
    jobs=[]
    for seed in (260927,260928):
        for representation in ('product','tensor'):
            for weighting in ('uniform','target'):
                prefix=representation+'_'+weighting
                control=representation+'_uniform' if weighting=='target' else 'product_uniform'
                jobs.append(dict(id=prefix+'_s'+str(seed),module='neural',seed=seed,kind='candidate',
                    parent_id=None,historical_parent_recipe=parent.name+'/'+representation+'_smooth_absolute_s'+str(seed),
                    mechanism_control=control+'_s'+str(seed),hypothesis=proposal['hypothesis'],
                    recipe=dict(target_scope='time',representation=representation,loss='smooth_absolute',log_weighting=weighting)))
    c.write(base/'CANDIDATES.json',jobs)

if __name__=='__main__':main()
