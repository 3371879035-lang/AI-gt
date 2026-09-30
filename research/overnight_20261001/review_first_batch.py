"""Read real completed predictions/curves and record the causal next batch."""
from pathlib import Path
import json
import numpy as np
from runner import ROOT,read,save,sha,now
def review():
    records=[read(p) for p in sorted((ROOT/'results').glob('C00*.json'))]
    experiments=sorted({r['experiment_id'] for r in records});summaries=[]
    for eid in experiments:
        rows=[r for r in records if r['experiment_id']==eid]
        if len(rows)!=3:raise RuntimeError('Do not judge a partially running mechanism')
        ablation=[]
        for r in rows:
            a=r.get('same_weights_step_ablation',{})
            if a:ablation.append(a['3']['metrics']['score']-a['0']['metrics']['score'])
        summaries.append({'experiment_id':eid,'completed_folds':[r['split'] for r in rows],
            'score_delta_vs_same_local_T2':[r['metrics']['score_delta_vs_same_local_parent'] for r in rows],
            'mean_score_delta':float(np.mean([r['metrics']['score_delta_vs_same_local_parent'] for r in rows])),
            'selected_epochs':[r['selected_epochs'] for r in rows],'same_weights_k3_vs_k0_score_gains':ablation,
            'training_scores':[r['metrics']['train_full']['score'] for r in rows],
            'outer_scores':[r['metrics']['test_full']['score'] for r in rows],
            'curve_evidence':[{'path':r['curves_path'],'sha256':sha(r['curves_path'])} for r in rows]})
    note={'created_at':now().isoformat(),'status':'FIRST_SIX_MECHANISMS_COMPLETED_LOCAL_ONLY','summaries':summaries,
        'findings':['Joint PC K3 improves over same-checkpoint K0 on all three development folds; the energy mechanism has a measured task signal.',
            'Independent Attention/PC still loses about 0.93 score to the exact local T2 and shows a fit/generalization gap. Increasing depth/epochs is not the next intervention.',
            'Parent Time PC selects epoch zero twice and loses on the only learned fold: current residual recipe is not promotable.',
            'Parent conditional density mostly selects zero epochs; the one tiny fold gain is not reliable new predictive structure.',
            'Independent likelihood-based density loses on all three folds and has a substantial train/query gap; do not keep its parameter/seed recipe alive.'],
        'metadata_correction':'Raw first-batch records retain the original Time scalar. exploration_feedback uses frozen-job task_weights and *_full metrics to project a correct dual/time objective in memory, with hashes; no training or row predictions changed.',
        'decisions':['Replace naive two-target coordinate geometry while keeping same-weight PC controls; implemented by explicitly selected GPT-6.1 Sol subagent.',
            'Explore low-rank distinct-feature third-order interactions plus additive control; this changes the input interaction hypothesis rather than the number of seeds.',
            'Rebuild W07b using each outer training subset own OOF calibration before matched-recipe ranking.'],
        'official_scores_used_for_decisions':False,'no_untouched_test_claim':True}
    save(ROOT/'FIRST_BATCH_REVIEW.json',note)
    history=experiments;specs=[('C007_ThirdOrderParentTime',3,'parent',[0,1],['existing_direction','tensor_interaction']),
        ('C008_ThirdOrderIndependent',3,'independent',[1,1],['independent_origin','tensor_interaction']),
        ('C009_AdditiveParentControl',1,'parent',[0,1],['control','existing_direction'])]
    exps=[]
    for i,(eid,degree,origin,weights,tags) in enumerate(specs):
        exps.append({'experiment_id':eid,'mechanism_id':eid,'parent_id':'canonical_fixed_T2_seven_network_v1','mechanism_parent_experiment':None,
            'family':'tensor_interaction','config':{'family':'tensor_interaction','degree':degree,'rank':6,'origin':origin,'task_weights':weights,
                'max_epochs':250,'patience':35,'eval_every':5,'batch_size':128,'lr':.002,'weight_decay':.05},
            'seeds':[261001],'folds':['dev0','dev1','dev2'],'hypothesis':'Distinct-feature third-order interaction factors may expose structure not learned by plain grouped point predictors; additive control tests ordinary residual correction.',
            'structural_edit':'Low-rank sums over i<j<k feature triples; repeated indices exactly removed by Newton identities' if degree==3 else 'Additive physical-loss control with no triple interactions',
            'component_edits':['input/distinct_feature_three_way_interactions','backbone/low_rank_factorization'],
            'tags':tags,'priority':i+6,'experiment_order':i+6,'estimated_cost_seconds':200.,'observed_history_ids':history,
            'external_evidence_refs':['FIRST_BATCH_REVIEW.json','old pair-factor models are not evidence of third-order success'],
            'claims_scope':'LOCAL ONLY; same canonical parent and historically reused partitions; not a new independent test'})
    path=ROOT/'proposals/C002_third_order_interactions.json';save(path,{'batch':'C002','created_at':now().isoformat(),'experiments':exps,
        'causal_feedback_path':str(ROOT/'FIRST_BATCH_REVIEW.json'),'causal_feedback_hash':sha(ROOT/'FIRST_BATCH_REVIEW.json')})
    state=read(ROOT/'SUPERVISOR_STATE.json');state['reviewed_jobs']=sorted(set(state['reviewed_jobs'])|{r['job_id'] for r in records});state['last_review_path']=str(ROOT/'FIRST_BATCH_REVIEW.json');save(ROOT/'SUPERVISOR_STATE.json',state)
    print(json.dumps({'reviewed_mechanisms':len(experiments),'proposed':str(path)},ensure_ascii=False))
if __name__=='__main__':review()
