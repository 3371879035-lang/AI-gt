"""Residual distributions also fail; prepare actual expert-function information."""
from pathlib import Path
import runner
import summarize
ROOT=Path(__file__).resolve().parent
summarize.summarize();summary=runner.read(ROOT/'LOCAL_SUMMARY.json')
rows=[s for s in summary['summaries'] if s['experiment_id'].startswith(('S2_C053','S2_C054','S2_C055'))]
if len(rows)!=3 or not all(s['completed'] for s in rows):raise ValueError('B10 incomplete')
observations=[]
for p in sorted((ROOT/'results').glob('S2_C05[345]*.json')):
    r=runner.read(p);c=runner.read(r['curves_path'])['selection']
    observations.append({'experiment':r['experiment_id'],'fold':r['split'],'settings':r['selected_settings'],
        'curve_checkpoints':[c[0],c[len(c)//2],c[-1]],'score_delta_same_W07_parent':r['metrics']['score_delta_vs_same_local_parent']})
runner.save(ROOT/'B10_FEEDBACK_REVIEW.json',{'time':runner.now().isoformat(),'summaries':rows,'representative_curves':observations,
    'diagnosis':['Time categories select epoch zero in two folds and harm the third; ordered thresholds reduce train MAE more strongly but worsen selection/query. Joint categories likewise provide no mean gain.',
        'The raw-field residual signal fails across point LAD, differentiable PC and categorical factorizations. Do not sweep bins, classifier depth or seeds for these recipes.',
        'The next representation will expose actual row-excluding expert-function disagreements, which were collapsed into only two scalar parent predictions in previous models.',
        'Replay each of the nineteen W07 members plus the actual baseline at every one of the eight nested teacher fit/query stages. All weights already fitted to the precise fit subset, build=False only, no deployment weights.',
        'These are feature preparation tasks, not three trained candidates. Once audited, PC/Attention can learn from functional contrasts rather than repeat raw-field residual correction. Old pool aggregation or fixed extrapolation is not claimed as new learning.'],
    'official_scores_used':False,'historical_development_reused':True,'unseen_confirmation_used':False})
history=[s['experiment_id'] for s in summary['summaries']];experiments=[]
for i in range(3):
    fold='dev'+str(i);eid='S2_P'+str(56+i).zfill(3)+'_ExpertFunctions_'+fold
    experiments.append({'experiment_id':eid,'mechanism_id':eid,'kind':'teacher_features_build','family':'nested_functional_features',
        'parent_id':'W07b_19_unique_members_fold_internal_calibration_v1','parent_bundle_directory':'data/parents_w07',
        'mechanism_parent_experiment':'S2_C054_W07OrdinalCDFDistribution',
        'config':{'family':'nested_functional_features','dimensions':20,'task_weights':[0,1]},'folds':[fold],'seeds':[261001],
        'hypothesis':'Actual nested expert disagreement may provide functional information absent from raw fields and scalar parents; replay existing lawful fit-local models before learning a new mechanism.',
        'structural_edit':'Representation: nineteen expert functions plus actual baseline as row-excluding contrasts to nested W07',
        'component_edits':['representation/nested_expert_function_contrasts'],
        'tags':['independent','feature_preparation_not_performance'],'priority':0,'experiment_order':56+i,'estimated_cost_seconds':300,
        'observed_history_ids':history,'external_evidence_refs':['B10_FEEDBACK_REVIEW.json','B08_PARENT_PREPARATION_REVIEW.json'],
        'claims_scope':'Preparation only; no new score or candidate claim; exact fit-local cache replay, never full deployment model or query supervision'})
runner.save(ROOT/'proposals/B11_nested_expert_contrast_features.json',{'batch':'S2_B11','created_at':runner.now().isoformat(),'experiments':experiments})
state=runner.read(ROOT/'SUPERVISOR_STATE.json')
state['reviewed_jobs']=sorted(set(state['reviewed_jobs']+[p.stem for p in (ROOT/'status').glob('S2_C05[345]*.json') if runner.read(p)['status']=='completed']))
state.update(status='B11_TESTED_READY_TO_QUEUE',research_state='FUNCTIONAL_INFORMATION_REPRESENTATION',latest_review='B10_FEEDBACK_REVIEW.json',training_is_not_currently_running=True)
runner.save(ROOT/'SUPERVISOR_STATE.json',state)
print({'reviewed_jobs':len(state['reviewed_jobs']),'functional_representation_preparation_folds':3})
