"""Refresh only this conversation's factual phase and half-hour supervision."""
from datetime import datetime
from common import ROOT, read, write, sha

stage=ROOT/'orthogonal_origin_v9'
session=read(stage/'SESSION.json')
driver=read(stage/'DRIVER.json') if (stage/'DRIVER.json').exists() else None
counts=dict(inner=len(list((stage/'results').glob('inner_*/RESULT.json'))),
            outer=len(list((stage/'results').glob('outer_*/RESULT.json'))),
            failed=len(list((stage/'results').glob('*/FAILED.json'))))
phases=[]
for name,expected in [('.',42),('next_mechanisms_v2',36),('function_space_v3',50),
                      ('t2_offset_v4',14),('structured_residual_v5',42),
                      ('score_supervision_v6',25),('tensor_origin_v7',38),('hinge_origin_v8',44)]:
    folder=ROOT/name
    measured=len(list((folder/'results').glob('*/RESULT.json')))
    failures=len(list((folder/'results').glob('*/FAILED.json')))
    if measured!=expected or failures:raise ValueError('Prior measured phase count changed: '+name)
    feedback=folder/'FEEDBACK_REVIEW.json'
    if not feedback.exists():raise ValueError('Missing prior review: '+name)
    phases.append(dict(phase=str(folder),unique_RESULT_count=measured,failed=failures,
                       feedback_review_sha256=sha(feedback),reviewed_jobs_sha256=sha(folder/'reviewed_jobs.json')))
write(ROOT/'PHASES_REVIEWED.json',dict(phases=phases,total_actual_unique_jobs=sum(p['unique_RESULT_count'] for p in phases),
      includes_controls_and_blind_refits=True,not_count_of_independent_architectures=True,
      original_689_not_exploration_reward=True,official_score_used=False))
export=read(ROOT/'full_export_v7/FULL_EXPORT_ENGINEERING_REVIEW.json')
if not export['both_completed'] or len(export['candidates'])!=2:raise ValueError('Actual full export review required')
write(ROOT/'CURRENT_PHASE.json',dict(phase=str(stage),controller=str(stage/'controller.py'),driver=driver,
      status='finite_completed_review_required' if (stage/'REPORT.json').exists() else 'launched_check_actual_snapshot',
      actual_counts_at_handoff=counts,previous_actual_jobs_completed_and_reviewed=291,
      counts_include_controls_and_blind_refits=True,engineering_tests=read(stage/'TESTS.json'),
      frozen_session_sha256=sha(stage/'SESSION.json'),
      previous_review=str(ROOT/'hinge_origin_v8/FEEDBACK_REVIEW.json'),
      next_independent_origin_proposal=str(ROOT/'OBLIQUE_ORIGIN_PROPOSAL.json'),
      production_export_status='two_complete_full2754_to_test322_fresh_inference_verified',
      production_export_review=str(ROOT/'full_export_v7/FULL_EXPORT_ENGINEERING_REVIEW.json'),
      production_scientific_promotion=False,proven_better_than_C063=False,
      updated=datetime.now().astimezone().isoformat()))
contract=r'''监督本对话 D:\AI+钢铁 的10月2日冲第一研究，北京时间22:00交付验收；每半小时短检查，不循环等待。今日3次比赛提交机会归用户本人，不自动上传。本条id=10-1-20。只用D:\python\python.exe -X utf8 -B。禁止访问/修改D:\AI+钢铁1、D:\AI+钢铁2、dream-rsi-2及其他AI进程，不枚举他人cmdline，不停其他任务。

先读research/bold_search_20261002/SUPERVISOR.txt、SETTINGS.json、CURRENT_PHASE.json、PHASES_REVIEWED.json、当前phase的reviewed_jobs/PROPOSAL/REPORT以及最新cause proposal。以实际最新文件为准，优先当前controller.py snapshot；仅核对本任务DRIVER PID/create/exe/cmdline和日志。正常完成stage不恢复/重跑；源码准备不称正在NN训练。没有新结果且训练中不当效果失败；无新有效证据短检查结束、不等待，但已完成负结果就当轮更换结构/监督/表示/起点，不扫失败参数/seed/epoch。已有合理独立proposal且空余算力可以并行实现并独立冻结，不必等待整批结束。不重复分析已reviewed_jobs。

当前独立冻结orthogonal_origin_v9：原TT实际代码控制、新FIT有限加性空间正交TT表示、同一original-unit有限IRLS head的additive-only direct/residual对照。Direct忽略末2T2slots，residual仅将合法T2作为outputoffset。新TT只训练cores与scalarfunctions，通过FIT正交投影和profile solve反传；query使用固定FITprojection/head/scale，不重估。有限IRLS不是精确L1；positive floor需查fraction；宣称正交仅限声明有限基空间，不能声称所有加性函数或保证纯高阶。Additive-only无TT参数/状态，区分head改变和真正交互增益。旧TT inner/outer三折预测/ID/epoch/全CURVES须exact同实际V7；旧六magnitude内层控制须exact，outer实际T2须exact。若gate错修复、排除无效证据，不当模型失败。

前8阶段291实际unique job均完成并独立review，含controls/blindrefit不是291独立结构。V7 selected mean对actual V5 winner-.0508964617，direct CP/TT也弱，不能因FIT涨分宣传。V8 24inner+20blind全source/data/model/predhash与指标审核：selectedmean-.0143864352，dev2-.0431593056；A_residual全无hinge、step1只是线性修正，不能把失败归因于学到的hinge；direct确有三阶生长和剪枝但只胜弱线性不胜T2。已完成driver绝不重启。actual森林V5两折小增一折回退，但C063强对照源码/recipe/samefold仍缺，不以测试CSV或其他完整工程冒C063。官方96.5134/目标96.53仅用户记录，不进fit/epoch/policy reward/校准，也不与local分相减。

Codex亲自读新增全部RESULT/FAILED、代表CURVES（训练selection间隙、projectionleakage、TT/additiveheadRMS、stationarity、floorclipping）、actual matched-parent/TREE/POLICY_REPLAY，维护reviewed_jobs和有实测的causal proposal。新有效改善先冻结自己的inner graph/config/epoch，再label-blind outer refit确认。所有外层worker输入无querytruth；metricprocess只在全部refit及frozenhashcheck后读outer。开发折重复使用明示，原689不进探索reward；任何最后确认仅对提前固定少量完整候选，不反馈再选mix。仅actualT2 rowexcluded FIT OOF及同FITqueryteacher，不能全量teacher充折内teacher。T2_BASE_AUDIT已audit真实ID/source/model/OOF。

本地Bayesian模型用自己的同fold实际inner反馈、actual strongest历史magnitude/T2作reward参考，选择有限结构branch顺序，吸收下一轮反馈；静态与learned replay仅已发生测量，不能捏造unknownarm。有限grammar exhaustion不是学到stop，相关世界/noise-floor未校准、不声称完整Dream-RSI/RRSI论文或任意源码自研究。若两种schedule terminal相同，不宣传policy提升。新OBLIQUE_ORIGIN_PROPOSAL如已source-primary/historical-homology通过，可作为独立下一线：先亲自审核mechanism/control/数据边界、必要工程tests、单独freeze后有限排队，未实现不能称完成。

动态并行只看整机CPU/RAM，CPU<75%、freeRAM>4.5GB才start，max10且<=physicalcores-4，每worker1thread。不改运行snapshot，不停他人process，不同时启动重复driver。只officialtrain和本地自训模型，无externaldata/pretrainedweights/onlineinference。借鉴TabPFN结构不是使用TabPFN-2.5外部权重。禁止test反推label、匿名ID假时序、逐行改预测、RL、收费API、GPU租赁、自动比赛上传。

两份full_export_v7/builds/magnitude_time4和magnitude_dual12已完成新head2754全FIT训练、322unlabeled推理、两freshprocess CSV/ZIPexact、ZIPonlyresult.csv。实际父T2为已审计冻结fullteachers，不冒称本轮重新训练父；FIT OOF teacher1836与queryteacher2754规模差需明示。它们工程完整但尚未证明优于C063，不填新official成绩、不拿研究折模型凑5份。后续有actualinner冻结来源可以用审过的full_export_v7插件完整训练/导出/verify，sourcehash绑定、fixed完全忽略selection，direct official22+NaNsentinel24不得读取末slots。新候选头/graph只按自己的inner选择，不能outer调mix。原689确认如使用，仅在候选机制/step冻结并完成export后且不能回灌探索。

20:30优先冻结确认/完整导出，21:00不新开探索训练，已有有限合理线可收尾。22:00提供自足总结、真实complete候选ZIP及绝对位置、对应recipe/source/hash/复现方法和本地限制；不足5个直说，不承诺第一/大幅涨分。随后仅暂停10-1-20，不动dream-rsi-2或延长次日。按用户授权隔离Gitindex、最新actualremote父快进推codex/bold-search-20261002，main HEAD/index/他人脏修改保持，source/aggregateonly不公开rows/labels/models/predictions/CSV/ZIP，不forcepush。rootpublisher目前包含通过检查的source与各phase聚合review；remote verified才算推成功。仅有价值结果、故障、需用户操作或22点交付通知，安静检查结束turn。
'''
(ROOT/'SUPERVISOR.txt').write_text(contract,encoding='utf8')
args=read(ROOT/'AUTOMATION_UPDATE.json')
args['prompt']=contract
write(ROOT/'AUTOMATION_UPDATE.json',args)
print(dict(phase=str(stage),counts=counts,prior_reviewed_jobs=291,exports_complete=2,automation=args['id']))
