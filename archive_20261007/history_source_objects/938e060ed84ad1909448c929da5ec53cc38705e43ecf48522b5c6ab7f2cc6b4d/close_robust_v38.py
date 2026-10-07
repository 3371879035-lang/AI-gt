"""Root closes already-read actual feedback after an independent complete audit."""
from datetime import datetime
import numpy as np
from common import ROOT,read,write,sha,alive
p=ROOT/'robust_origin_v38'
assert read(p/'AUDIT_COMPLETED.json')['complete'] and not (p/'AUDIT_FAILED.json').exists()
assert not alive(read(p/'DRIVER.json')['identity']) and not alive(read(p/'AUDIT_DRIVER.json')['identity'])
f=read(p/'FEEDBACK_REVIEW.json');c=read(p/'REPRESENTATIVE_CURVES_REVIEW.json')
assert f['all_checks_passed'] and len(f['evidence'])==f['completed_unique_jobs']==98
assert len(read(p/'reviewed_jobs.json')['reviewed'])==98
for e in f['evidence']:
 assert e['source_data_model_prediction_hashes_valid'] and e['saved_inference_exact']
 assert sha(p/'results'/e['id']/'RESULT.json')==e['result_sha256']
assert c['all_saved_artifacts_audited'] and c['representative_full_trajectory_count']==9
assert len(c['all_new_curves'])==72 and all(v['conditional_head_recomputed_exact'] for v in c['all_new_curves'])
o=read(p/'OUTER_REVIEW.json');rep=read(p/'POLICY_REPLAY.json')
assert all(w['static'][-1]['best']==w['learned'][-1]['best'] for w in rep['worlds'])
pair=[]
for fold in ('dev0','dev1','dev2'):
 for origin in ('time','dual','direct'):
  a=next(v for v in c['all_new_curves'] if v['job']==f'inner_B_{origin}_robust_implicit_{fold}')
  b=next(v for v in c['all_new_curves'] if v['job']==f'inner_B_{origin}_l2_{fold}')
  z=next(v for v in c['all_new_curves'] if v['job']==f'inner_B_{origin}_robust_stop_features_{fold}')
  pair.append(dict(fold=fold,origin=origin,
   completed_inner_implicit_minus_L2=a['curves'][-1]['selection']['score']-b['curves'][-1]['selection']['score'],
   completed_inner_implicit_minus_stopped=a['curves'][-1]['selection']['score']-z['curves'][-1]['selection']['score'],
   full_120_IFT_attention_gradient=a['attention_gradient_sum'],
   maximum_head_stationarity=a['maximum_head_stationarity']))
interpretation=[
 'All 24 new Time/dual branches choose0. Robust converged head and IFT do not beat their own-inner T2 start; unchanged outer Time/dual outputs are inherited T2, not newly learned gain.',
 'At120 implicit Time FIT97.396/97.446/97.487 versus inner95.576/95.548/95.502. At120 dual FIT98.307/98.277/98.214 versus inner94.581/94.910/95.037. This gap persists despite converged conditional estimating equations.',
 'Robust direct improves substantially relative to stopped-supervised-feature-gradient control, with genuine attention/numeric gradient and learned state. Its matched L2 comparison is mixed; frozen outer implicit minus L2 +.010382/-.224121/+.207173. Still outer implicit versus strong -2.513104/-2.779592/-2.591087. Not simply inactive or solely proven overfitting.',
 'Every saved selected conditional coefficient re-solves exactly from its actual FIT targets and design. All stationarity values <=1e-9, Newton and IFT tests valid, actual PC lowers energy, new floor0. These are engineering/state evidence, not generalization or noise-floor proof.',
 'Stopped control explicitly has auxiliary-only feature learning and zero supervised attention gradient; not equal active capacity. L2/implicit share architecture/init/exposure. First-order IFT is not MAML second order.',
 'Finite winner strong [0,0,-.0117217890093], mean-.0039072630031 consists of inherited forest/older episodic models. No V38 gain or new candidate; no delta/lambda/seed/epoch/width rescue.',
 'All98 artifacts/source/data/model/pred/CURVES/STAGES/saved inference/dual metrics independently checked. Nine prospectively fixed inner trajectories rebuilt exactly, not allNN. Six actual V37 full histories and historical forest/T2 pre-truth controls exact.',
 'All observed static/learned replay terminals equal. Reused devfolds, related worlds and uncalibrated noise-floor explicit; original689 and official scores absent from search. Next mechanism changes full neural parameter distribution and integrated function, not this robust solver.']
summaries=[dict(job=v['job'],stage=v['stage'],selected=v['selected'],curves=v['curves'],
 attention_gradient_sum=v['attention_gradient_sum'],numeric_gradient_sum=v['numeric_gradient_sum'],
 maximum_head_stationarity=v['maximum_head_stationarity'],actual_FIT_exposures=v['actual_FIT_exposures'],
 complete_trajectory_rebuilt=v['complete_trajectory_rebuilt']) for v in c['all_new_curves']]
review=dict(status='root_interpretation_complete_no_promotion',actual_unique_jobs=98,
 all_new_curve_summaries=summaries,actual_outer_rows=o['rows'],frozen_winner=o['aggregates'],
 actual_paired_comparisons=pair,actual_policy_replay=rep,interpretation=interpretation,
 all_saved_artifacts_audited=True,all_trajectories_rebuilt=False,representative_full_rebuilds=9,
 representatives_chosen_before_training_and_new_outer_metrics=True,
 scientific_promotion=False,new_submission_created=False,development_folds_reused=True,
 original689_used=False,official_scores_used=False,noise_floor_calibrated=False)
write(p/'ROOT_CURVE_INTERPRETATION.json',review)
f.update(status='complete_root_interpreted_no_promotion',promotion_requires_root_interpretation=False,
 root_interpretation_sha256=sha(p/'ROOT_CURVE_INTERPRETATION.json'))
write(p/'FEEDBACK_REVIEW.json',f)
r=read(p/'reviewed_jobs.json');r['root_interpretation_sha256']=sha(p/'ROOT_CURVE_INTERPRETATION.json')
write(p/'reviewed_jobs.json',r)
reg=read(ROOT/'PHASES_REVIEWED.json')
reg['phases']=[v for v in reg['phases'] if v['phase']!=str(p)]
reg['phases'].append(dict(phase=str(p),unique_RESULT_count=98,failed=0,
 feedback_review_sha256=sha(p/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(p/'reviewed_jobs.json')))
reg['total_actual_unique_jobs']=sum(v['unique_RESULT_count'] for v in reg['phases'])
reg['total_actual_unique_jobs_reviewed']=reg['total_actual_unique_jobs'];assert reg['total_actual_unique_jobs_reviewed']==2229
write(ROOT/'PHASES_REVIEWED.json',reg)
nextp=read(ROOT/'WEIGHT_DISTRIBUTION_ORIGIN_PROPOSAL.json')
nextp['prior_audit_status']='98 artifacts and9 predetermined full trajectories passed; root reviewed all curves/dual outer/pairs/replay'
nextp['prior_root_review_sha256']=sha(p/'ROOT_CURVE_INTERPRETATION.json')
write(ROOT/'WEIGHT_DISTRIBUTION_ORIGIN_PROPOSAL.json',nextp)
record=dict(phase='robust_origin_v38',status='finite_phase_complete_root_reviewed_pending_new_mechanism',
 driver_identity=read(p/'DRIVER.json')['identity'],driver_alive=False,
 source_sha256=read(p/'SESSION.json')['sources']['robust_model.py'],
 inner_completed=51,blind_completed=47,failures=0,root_reviewed_unique_jobs=2229,
 audit_identity=read(p/'AUDIT_DRIVER.json')['identity'],audit_completed=True,audit_failed=False,
 root_interpretation_sha256=sha(p/'ROOT_CURVE_INTERPRETATION.json'),
 latest_proposal='WEIGHT_DISTRIBUTION_ORIGIN_PROPOSAL.json',
 next_mechanism_status='8 numerical checks only; full weight-distribution model/check/freeze/training not implemented',
 running_own_workers=0,checked_at=datetime.now().astimezone().isoformat(),no_new_submission=True)
write(ROOT/'CURRENT_PHASE.json',record)
header="""最新root闭环：robust_origin_v38正常完成51inner+47unique blind、0fail，driver18020和audit36928正常结束不重启。root已复核98artifact/hash/saved inference/双metric及全部selectedFIT条件head重解exact、9预先固定inner全轨迹exact；亲读36new inner完整checkpoint摘要、全部36new outer角色双metric/实际strong父子/replay，ROOT_CURVE_INTERPRETATION/reviewed_jobs完成。总2229actualuniquejob已review含controls/refits，不是2229算法。

全部24newTime/dual选0；implicitTime full120 FIT97.396/97.446/97.487、inner95.576/95.548/95.502；dual FIT98.21-98.31而inner94.58-95.04。IFT确有真实feature/attention梯度，stationarity全部<=1e-9、PCenergy下降、newfloor0，非inactive/solver错误。Direct对matched L2 frozenouter+.010382/-.224121/+.207173混合且对strong仍低2.51-2.78。Winner对strong[0,0,-.0117217890093]mean-.0039072630031继承森林/旧episodic，不是V38gain；不推广、不出ZIP、不扫delta/lambda/seed/epoch/width。六actualV37 fullcurve/event/pred/ID/step以及forest/T2控制盲gate先truth。static/learnedterminal全同，不宣称policy提升。9代表是在训练及任何新outer指标前固定，不能泛称全部NN重建。

最新WEIGHT_DISTRIBUTION_ORIGIN_PROPOSAL仅新完整机制提案，weight_distribution_primitives_v39八数值checks通过，没读officialFIT，完整model/actualgate/freeze/train未做。PrimarySWA3.2Algorithm1和SWAG3.3-3.4/Algorithm1及作者collect_model/sample_fullrank已读；本目录窄边界搜索没找到SWA/SWAG同构，不宣称全历史首次。下一半小时落实有依据的新parameter-state分布/函数积分：actualsameFIT V12七专家原/扩展/hidden起点，同真实普通trajectory endpoint/parametermean/functionbankmean/固定8antithetic Gaussian integral配对，online mean/second/updated-mean deviations rank<=8 covariance .5*(diag+DD.T/(K-1))。原capsule/归一化/reference/log_center/旧Iron不可扰动；保留完整T2 round10 Product和MDV2 restored公式，不拿全量部署权重充fold。ConstantAdamW而非paperSGD、短16epoch只是显式adaptation，不保证posterior/flatness/泛化；参数均值可能只是更早有效checkpoint，必须匹配自己的普通历史控制。先审数据/capsule/hash/weight schema/source同构，完整代数/隔离/save-load/ordinary actual完整轨迹tests，独立freeze有限动态并行，不扫window/rank/covscale/samplecount/seed。只能owninner选择0/2/4/8/12/16完成点再freeze blindouter，outer不能挑mix/scale。

目前没有NN在训，正常finite结束不是故障；V33-V38所有本批有限driver/audit不恢复。下一短检查落实新有依据机制，不因负结果结束整体任务。22点验收不变；没有新official96.53或合格比赛ZIP，不凑5个。

"""
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf-8')
tail=old[old.rfind('监督本对话 D:\\AI+钢铁 的10月2日研究'):]
assert tail.startswith('监督本对话')
(ROOT/'SUPERVISOR.txt').write_text(header+tail,encoding='utf-8')
a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=header+tail
write(ROOT/'AUTOMATION_UPDATE.json',a)
print(dict(root_reviewed_new=98,total_reviewed=2229,paired=pair,
 audit_scope='all artifacts/heads;9 complete inner trajectories',next_model_implemented=False))
