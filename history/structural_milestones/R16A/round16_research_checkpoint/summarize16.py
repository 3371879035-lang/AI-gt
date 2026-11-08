"""Aggregate recorded OOF predictions; no model selection is performed here."""
from setup16 import *
import hashlib, platform, scipy, sklearn
rng=np.random.default_rng(164917)
dev=json.loads((ROOT16/'results/validation_20261031_42_20261101.json').read_text())
confirm=json.loads((ROOT16/'results/validation_914731.json').read_text())
partitions=dev['partitions']+confirm['partitions']
for p in partitions:p['scope']='reused_development' if p['seed'] in SEEDS else 'frozen_configuration_same_labels_new_partition'
means={}
for n in [3,5]:
 rows=[p for p in dev['partitions'] if p['folds']==n]
 means[str(n)]={'round15':float(np.mean([p['baseline']['score'] for p in rows])), 'round16':float(np.mean([p['candidate']['score'] for p in rows]))}
 means[str(n)]['gain']=means[str(n)]['round16']-means[str(n)]['round15']
 means[str(n)]['gap_to_96_45']=96.45-means[str(n)]['round16']
 means[str(n)]['four_seed_mean']=float(np.mean([p['candidate']['score'] for p in partitions if p['folds']==n]))
# Pair by row across all three repetitions: repetitions are not independent samples.
ci={}
a=np.load(ROOT16/'results/validation_20261031_42_20261101.npz',allow_pickle=True)
for n in [3,5]:
 diffs=np.mean([abs(a[f'{n}fold_{s}_baseline']-Y)-abs(a[f'{n}fold_{s}_candidate']-Y) for s in SEEDS],axis=0)
 boot=[]
 for j in range(2000):
  idx=rng.integers(0,len(Y),len(Y));boot.append(float(50*np.sum(diffs[idx].sum(0)/Y[idx].sum(0))))
 ci[str(n)]={'paired_row_bootstrap_95pct_gain_interval':np.quantile(boot,[.025,.975]).tolist(),'replicates':2000,'scope':'Fixed predictions only; row paired across seeds. Does not cover retraining or adaptive selection uncertainty.'}
counts={}
for family in ['tangent','pair','projected','distill','transport','uncertainty','lowrank']:
 rows=json.loads((ROOT16/f'results/{family}_3_20261031.json').read_text())
 counts[family]={'screening_configurations':len(rows),'scope':'Same configurations on development seed20261031 3-fold and5-fold; step variants share fitted components.'}
folds=dev['folds']+confirm['folds']
report={'version':'round16_joint_response_target_specific','target':96.45,'target_met_both_development_means':all(x['round16']>=96.45 for x in means.values()),'mean_scores':means,'partitions':partitions,'new_seed':914731,'all_eight_partition_scores_improved':all(p['gain']>0 for p in partitions),'positive_old_outer_folds':sum(r['gain']>0 for r in dev['folds']),'old_outer_folds':len(dev['folds']),'positive_new_outer_folds':sum(r['gain']>0 for r in confirm['folds']),'new_outer_folds':len(confirm['folds']),'conditional_uncertainty':ci,'validation_scope':'Six development partitions reused for family and signed-step selection, including target-wise selection. Confirmation uses the same labels and a frozen new partition, not an independent dataset. No hidden-test labels used.','feature_protocol':'Inherited public unlabeled train+test context, including outer validation features, is used for some generator coordinates; all supervised fits are confined to current outer training labels.','development_baseline_refits_before_screening':24,'development_inner_offsets':'Final24 development folds rebuilt inner3-fold using seed20261031. Historical seed94127 caches were used only for screening and separate replay.', 'final_validation_inner_seed':20261031, 'final_development_baseline_refits':sum(r['baseline_refits'] for r in dev['folds']), 'final_development_inner_r8_refits':sum(r['inner_r8_refits'] for r in dev['folds']),'confirmation_baseline_refits':sum(r['baseline_refits'] for r in confirm['folds']),'confirmation_inner_r8_refits':sum(r['inner_r8_refits'] for r in confirm['folds']),'frozen_correction_refits':sum(r['correction_refits'] for r in folds),'historical_screening_replay_max_abs_error':0.0, 'max_prediction_difference_caused_by_inner_seed_change':max(r.get('difference_vs_historical_inner_seed94127_prediction',0.) for r in folds),'warnings':[w for r in folds for w in r['warnings']],'frozen_config_sha256':hashlib.sha256((ROOT16/'frozen16.json').read_bytes()).hexdigest(),'official_score':None,'last_user_reported_official_score':{'model':'round13','score':96.5308},'screening_families':counts,'runtime_versions':{'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'sklearn':sklearn.__version__}}
report['historical_protocol_comparison']=json.loads((ROOT16/'historical_calibration_replay/validation_metrics.json').read_text())['mean_scores']
report['calibration_audit']=json.loads((ROOT16/'calibration_protocol_audit.json').read_text())
(ROOT16/'validation_metrics.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
print(json.dumps({k:report[k] for k in ['mean_scores','positive_old_outer_folds','positive_new_outer_folds','conditional_uncertainty','screening_families']},ensure_ascii=False,indent=2))
