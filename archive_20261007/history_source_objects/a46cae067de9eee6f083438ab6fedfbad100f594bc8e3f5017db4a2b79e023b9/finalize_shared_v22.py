"""Bind audited shared-field results to an independently testable geometry proposal."""
from datetime import datetime,timezone,timedelta
from common import ROOT,read,write,sha,alive
phase=ROOT/'shared_origin_v22';review=read(phase/'FEEDBACK_REVIEW.json')
if alive(read(phase/'DRIVER.json')['identity']):raise RuntimeError('Finite stage still running')
if not review['all_checks_passed'] or review['completed_unique_jobs']!=50 or len(read(phase/'reviewed_jobs.json')['reviewed'])!=50:raise ValueError('Complete source-bound root audit required')
if any(not p['same_actual_learned_bank_mean_last'] or not p['same_actual_uniform_field_burn_Time_and_dual'] for p in review['paired_comparisons']):raise ValueError('Actual pairing')
diag=ROOT/'FIT_SOFT_COORDINATE_DIAGNOSTIC.json';geometry=read(diag)
if any(not r['only_FIT_features_used'] or r['query_features_or_truth_read'] for r in geometry['rows']):raise ValueError('Geometry evidence boundary')
paired=review['paired_comparisons']
def values(k):return [float(p[k]) for p in paired]
direct=values('completed_shared_minus_uniform_direct_inner');time=values('completed_shared_minus_uniform_Time_inner')
outer=[p['deltas_vs_actual_strong_parent']['F_direct_shared'] for p in paired]
findings=[
    'Completed27inner+23unique blind,0fail. All50 source/data/model/pred/CURVES/STAGES hashes, saved inference/dual metrics audited; full FIT-only current state banks and events reconstructed exactly without reward/reselection.',
    'Three actual V21 fixed-soft controls reproduce complete events/curves/predictions/IDs/steps; six old forest curves exact and actualT2outer exact. PRE_METRIC_GATE preceded query truth.',
    'Same actual learned-field bank mean/last, same actual uniform-field burn for Time and both direct heads. Current node counts and field probability state summaries checked, no repeated bank-count pseudoobservations.',
    'Completed shared-vs-uniform independent direct inner changes: '+repr(direct)+'. This is a matched representation benefit, not strong-parent gain.',
    'Completed shared-vs-uniform Time inner changes: '+repr(time)+'. All shared/uniform Time branches choose0; completed shared Time does not surpass samefold T2.',
    'Frozen independent shared direct outer changes against actual strongest parents: '+repr(outer)+'. No new submission candidate.',
    'Stagewinner gain against actual strongest parents comes only from inherited old forest/zero T2. Learned/static terminal replay agrees; no demonstrated policy uplift.',
    'FIT raw-scale geometry: median IQR/range .2195/.2336/.2268;8/9/9 of22 fields below .2 and2/1/1 below .1. This is feature-only geometry evidence, not proof of irrelevant fields, compression causing failure or irreducible noise.',
    'Historical NODE already used a FIT99-quantile normal transform. Do not call quantile preprocessing new globally; the untested combination here is monotone rank coordinates within shared soft posterior tree geometry, with paired exact raw controls.',
    'Finite chains do not prove posterior convergence or a noise floor. Reused devfolds, related replay worlds and finite grammar remain explicit; original689 sealed, official and querytruth absent from fit/epoch/reward.'
]
review.update(causal_findings=findings,root_interpretation_complete=True,promotion_requires_root_interpretation=False,scientific_promotion=False,
              FIT_geometry_diagnostic=str(diag),FIT_geometry_diagnostic_sha256=sha(diag));write(phase/'FEEDBACK_REVIEW.json',review)
registry=read(ROOT/'PHASES_REVIEWED.json');entry=dict(phase=str(phase),unique_RESULT_count=50,failed=0,feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),reviewed_jobs_sha256=sha(phase/'reviewed_jobs.json'))
registry['phases']=[p for p in registry['phases'] if p['phase']!=str(phase)]+[entry]
total=sum(p['unique_RESULT_count'] for p in registry['phases'])
if total!=949:raise ValueError('Actual distinct job count')
registry.update(total_actual_unique_jobs=total,total_actual_unique_jobs_reviewed=total);write(ROOT/'PHASES_REVIEWED.json',registry)
p=read(ROOT/'SHARED_SPLIT_ORIGIN_PROPOSAL.json');p.update(status='complete_independently_reviewed_not_promoted',completed_counts=dict(inner=27,unique_blind_outer=23,failed=0),
    feedback_review=str(phase/'FEEDBACK_REVIEW.json'),feedback_review_sha256=sha(phase/'FEEDBACK_REVIEW.json'),driver_normal_ended=True,scientific_promotion=False,
    next_action='Change probability geometry; no field concentration/tree/depth/seed/sweeps grid.');write(ROOT/'SHARED_SPLIT_ORIGIN_PROPOSAL.json',p)
now=datetime.now(timezone(timedelta(hours=8))).isoformat();proposal_path=ROOT/'RANK_GEOMETRY_ORIGIN_PROPOSAL.json'
proposal=dict(status='causal_proposal_not_implemented',implemented=False,engineering_checked=False,independently_frozen=False,training_started=False,created=now,
    mechanism='FIT-only monotone rank probability geometry inside posterior soft trees',actual_source=str(phase/'FEEDBACK_REVIEW.json'),actual_source_sha256=sha(phase/'FEEDBACK_REVIEW.json'),
    actual_FIT_geometry_diagnostic=str(diag),actual_FIT_geometry_diagnostic_sha256=sha(diag),evidence=findings,
    hypothesis_not_proven='Raw-range logistic gates use metric distances sensitive to uneven marginal density. Monotone FIT rank coordinates change soft path function geometry while preserving actual FIT hard cut partitions. This may improve smooth-tree representation; raw compression has not been proven to explain the score gap.',
    change='Estimate each numeric field monotone rank map solely from own FIT features, freeze ties/endpoints/extrapolation and cuts; query features never fit the map. Keep fixed .1 width, correlated joint leaves, same budget and field modes. Independent raw22 transformed-direct and legal T2 Time residual are separate starts, not tuning a failed concentration/seed recipe.',
    primary_sources=[dict(title='Linero/Yang SBART',url='https://arxiv.org/abs/1707.09461',inspected=['Section2.3 pp8-9 rank/quantile normalization to unit interval'],
                         scope='Borrow probability-coordinate idea only. FIT support and shared-field MH remain the independently derived constrained variant, not full SBART.')],
    historical_homology=dict(scope='Narrow own four research directories, no global novelty claim',existing='NODE uses FIT99-knot normal transform; rank preprocessing is already known in repository.',
        distinction='Shared soft posterior path probabilities and posterior interaction representation in FIT ranks with actual raw-coordinate controls; not deterministic NODE, mere output calibration or a preprocessing novelty claim.'),
    declared_protocol=dict(FIT_rank_only=True,exact_raw_controls_required=True,quantile_knots_not_hyperparameter_grid=True,
        tie_rule='Declare before FIT; use sorted unique FIT knots with average ranks and monotone interpolation normalized to unit interval, constants safe.',
        endpoints='Declare and test query tails; clamped to FIT endpoint coordinates, no query-dependent extension.',
        cut_rule='Corresponding raw midpoint thresholds must map to transformed midpoint thresholds under piecewise-linear interpolation, preserving FIT hard routing including ties; test before freeze.',
        transformed_soft_function='Soft mass operates on frozen transformed features and cuts, so function differs despite preserved hard partition. Same RNG does not guarantee shared raw/rank burn; do not claim identical burn across different coordinates.',
        query_labels='Physically absent teacher/refit/worker/model/optimizer; query features only apply frozen FIT map.',
        selection='Owninner zero-or-one completed bank, freeze graph/config/step before blindouter; original689 sealed and reuseddevfolds explicit.'),
    finite_branches=['Actual T2 and strong forest Time/dual',
        'Exact actual V22 raw-coordinate uniform-field Time and shared-field Time controls',
        'Exact actual V22 raw-coordinate uniform-field direct dual control',
        'FIT-rank uniform-field Time and independent direct dual',
        'FIT-rank shared-field Time and independent direct dual',
        'Same actual transformed shared-Time bank mean-versus-last'],
    necessary_engineering_checks=['Monotone ties/constants/endpoints and corresponding FIT hard split partitions exact.',
        'FIT coordinate map independent of query features/labels or selection labels; direct ignores NaN parents, residual oldIron exact.',
        'Nonlinear coordinate changes soft mass on nonuniform tiny FIT data while hard partitions remain unchanged; affine/equispaced controls consistent.',
        'Mass/joint posterior/support-normalizer MH unchanged, same rank-uniform/shared actualburn and same shared bank decoder control.',
        'Fresh saved inference exact with frozen transform dependency; actual raw V22 complete trajectories and historical strong controls exact before metrictruth.'],
    constraints=['Only official FIT data/self-trained models; no external weights/data/onlineAPI/RL/cloudGPU/test inversion.',
        'Necessary tests then independent freeze; fixed finite treatment and ownfold feedback, not feature-transform/width/depth/seed sweep.',
        'Public source/aggregate only; private FIT knots, probabilities, leaf parameters and rows remain private.'],
    external_data_or_weights=False,official_score_used=False,scientific_promotion=False,new_submission_created=False,noise_floor_calibrated=False,
    next_action='Audit previous NODE homology and implement a paired FIT-rank soft geometry; source/check/freeze/training not done.')
write(proposal_path,proposal)
c=read(ROOT/'CURRENT_PHASE.json');c.update(status='complete_independently_reviewed_not_promoted',updated=now,total_actual_unique_jobs_reviewed=949,
    actual_counts_at_handoff=dict(inner=27,unique_blind_outer=23,failed=0),driver_normal_ended=True,completed_inner=27,completed_outer=23,failures=0,
    completed_review=str(phase/'FEEDBACK_REVIEW.json'),next_independent_origin_proposal=str(proposal_path),next_cause_proposal=str(proposal_path),
    next_origin_real_training_started=False,scientific_promotion=False,new_submission_created=False);write(ROOT/'CURRENT_PHASE.json',c)
prefix='''最新实测覆盖：shared_origin_v22正常完成27inner+23unique blind、0fail，driver38568正常结束不重启。root复核全部50source/data/model/pred/CURVES/STAGES hash、saved推理/双目标metric及完整FIT-only bank/events exact；三个actualV21固定soft控制full曲线/事件/预测/ID/step全exact，六森林fullcurves及actualT2outer exact；PRE_METRIC_GATE先truth。949actual unique jobs已review含controls/refits不是949算法。

共享field学习相对同实际uniform-field burn对照direct inner变化'''+repr(direct)+'''；Time变化'''+repr(time)+'''。全部Timeuniform/shared/last选0，独立shared direct outer对strong为'''+repr(outer)+'''，仍未胜强父。实际field状态/topology/函数均更新，当前counts及support normalizer校正检查通过，不是采样器inactive。winner对strong0继承；static/learnedterminal相同，不宣传policy提升，不出新ZIP、不扫alpha/tau/treecount/depth/seed/sweeps。

最新RANK_GEOMETRY_ORIGIN_PROPOSAL.json仍仅提案，源码/check/freeze/训练未做。FIT_SOFT_COORDINATE_DIAGNOSTIC仅FITfeatures：IQR/range median .2195/.2336/.2268，8/9/9fields<.2，2/1/1<.1，不证明压缩导致误差。下一改为FIT-only秩概率坐标中的soft posterior路径，primarySBART2.3rank规范已读；历史NODE有FIT99normaltransform，不能冒称预处理新方法。必须保留actualV22 rawuniform/sharedTime及rawdirectcontrols，rankuniform/sharedTime和raw22independentdual；声明ties/constants/endpoints与querytails，冻结FIT map，测试对应cut的FIT硬路由保持及softmass真正改变。raw/rank不是同actualburn，rankuniform/shared才同burn；fixedtau.1与jointleaf/supportMH保持。仅owninner0/complete1freeze后blindouter。当前无新模型在训，正常完成不是故障；下一次落实合理新表示，仍22点验收。

'''
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8');at=old.find('监督本对话 D:\\AI+钢铁')
if at<0:raise ValueError('Persistent contract')
prompt=prefix+old[at:];(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf8');a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',a)
print(dict(status='complete_and_independently_interpreted',actual_total_unique_jobs=total,next_proposal=str(proposal_path),next_training_started=False,shared_direct_inner=direct,shared_Time_inner=time,shared_direct_outer_vs_strong=outer))
