"""Record actual V5 handoff and a compact, current supervisory contract."""
from datetime import datetime
from common import ROOT, read, write, sha
stage=ROOT/'structured_residual_v5'
write(ROOT/'V5_PREPARE_IMPORT_REPAIR.json',dict(
    error='Dynamic module with dataclass was not registered in sys.modules',
    fixed='Register imported source module before execution; exact owned partial-stage file-set resume',
    before_any_source_freeze_or_training=True,model_performance_failure=False,
    builder_sha256=sha(ROOT/'build_structured_v5.py'),tests=read(stage/'TESTS.json')))
report=read(ROOT/'t2_offset_v4/REPORT.json')
write(ROOT/'CURRENT_PHASE.json',dict(phase=str(stage),controller=str(stage/'controller.py'),
    driver=read(stage/'DRIVER.json'),prior_actual_jobs=142,
    prior_all_completed_and_reviewed=True,counts_include_controls_and_refits=True,
    previous_review=str(ROOT/'t2_offset_v4/FEEDBACK_REVIEW.json'),
    engineering_tests=read(stage/'TESTS.json'),status='running_at_handoff',
    updated=datetime.now().astimezone().isoformat()))
prompt='''监督本对话 D:\\AI+钢铁 的10月2日冲第一结构研究至北京时间22:00验收，每半小时短检查，不循环等待，不在无新变化时频繁通知。仅10-1-20属于本任务。D:\\AI+钢铁1、D:\\AI+钢铁2及dream-rsi-2和其他AI进程完全保护，禁止访问或干预。只用D:\\python\\python.exe -X utf8 -B。
先读research/bold_search_20261002/SUPERVISOR.txt、SETTINGS.json、CURRENT_PHASE.json、最新PROPOSAL/REVIEW和reviewed_jobs，以最新实际文件阶段为准。当前structured_residual_v5已15工程checks通过、独立源码freeze并启动，run绝对controller.py snapshot，核对自己的DRIVER PID/create/exe/cmdline、log、RESULT/FAILED/REPORT，正常完成不重启。原前四阶段全部正常完成0失败，共142actual任务包含controls和blind refits，不是142独立模型。V4全部14RESULT/CURVES和hash已读，3actualT2controls逐位相同；outer对同foldT2均值+.0001713314，dev0+.0013960/dev1zero/dev2-.0008820，dev2 Time增益被Iron下降抵消，不推广。未测TR_imq_function不许冒称失败。V5_prepare dataclass动态import缺sys.modules是已在freeze前修复的工程错误，记录V5_PREPARE_IMPORT_REPAIR，绝非模型效能证据。
V5三条实质线：raw/actualmean/predictedrate-Time条件IMQ函数先验；原单位Charbonnier近似官方L1的双目标函数（独立head与不同字段支持的Time-rate耦合）；honest森林（每树partition与叶CDF estimation FIT行物理分离、残差经验中位数，Time/dual）。所有条件IMQ起点有保留探测预算，不能没测先否决；字段坐标不新增信息。Bayesian模型吸收本fold实际inner反馈排branch/order/batch/stop并回放真实树，Codex亲自诊断扩展新结构；有限语法、相关worlds、noise-floor未校准，不声称完整Dream-RSI/RRSI、自主任意源码或已证明策略提升。固定seed/epoch轮换不是结构研究。
每次新完成亲自读全部实际metrics、代表curves、matched local父子和POLICY_REPLAY，维护reviewed_jobs和有实测因果PROPOSAL。有效负结果当轮转实质结构/监督/表示/起点，不继续清楚失败参数、seed、层数或要求再两三轮证明；实现错误修复并排除无效证据。正在训无新结果不是失败；空余资源可并行合理独立假说，动态总CPU<75%/freeRAM>4.5GB，max10每worker1线程且<=physicalcores-4，不枚举或停止其他AI。不要修改运行snapshot或重复启动。无新证据且资源满才结束短检查；阶段正常完成后仍继续有依据下一有限线，直到交付。
数据只官方训练+本地自训T2。T2_BASE_AUDIT valid=true验证actualsource/264canonicalweights+220fullweights/24+20fits/ID排除/fullOOF/hash。V4data是官方22field+两列合法T2mean，fit用row-excluded selection_train_oof/train_oof，query用同FIT训练selection_valid_pred/valid_pred，V5直接hash绑定相同源。model从数值不能自己证明OOF，DATA_MANIFEST/audit必需。Outer/query真值物理不进worker/teacher/refit/inference/optimizer；inner selection仅选checkpoint，fixed需完全忽略selection；graph/epoch/mix先freeze再盲outer。禁部署全量teacher充折内teacher。原689确认不进explorationcontroller，dev已复用必须明示；官方96.5134/leader96.53只是用户回执/目标，不进fit/校准/epoch/policyreward、不与local相减。新强路线除了T2需核对实际C063本地历史可用性、同recipe同fold合法匹配，不用官方成绩冒控制。
真实新提交必须full2754 residual训练及322测试导出、完整冷训练/冻结模型推理源码和离线fresh推理复现。合法全量OOF在research/full_export_top5_20261001/teachers/fit_oof{0,1,2}/prediction.npz按query_ids对齐data/official_train.npz双输出覆盖各行一次，不用fullmodel自身FIT预测。full322T2模型teachers/full_test/restricted_bank/canonical_fits/cc425190b70073a873f648bc/models，同源source/t2/canonical_source/runtime.py；实际权重/源audit已有hash，仍需自己fresh输出绑定。没有新合格模型不能把fold研究模型/旧ZIP换名凑数。禁外部预训练权重/外部数据/在线推理API、test反推、匿名ID假时序、逐行手修、RL、收费API、租GPU、自动比赛上传。
20:30优先冻结确认和全量导出，21:00不新开探索训练，22:00给自足报告、真实完整ZIP及位置/复现方法和local限制，合格候选不足直说。按授权隔离Git index以实际remote父快进推本任务源码和聚合证据到codex/bold-search-20261002，保护main HEAD/index/脏修改，不发布data/行级labels/weights/results/CSV/ZIP，不强推，remote verified才算成功。完成后只暂停10-1-20，不动其他自动化或延长到次日。仅有价值结果、故障、需用户操作、22点交付时通知。
'''
(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf-8')
(stage/'SUPERVISOR.txt').write_text(prompt,encoding='utf-8')
args=read(ROOT/'AUTOMATION_UPDATE.json');args['prompt']=prompt
write(ROOT/'AUTOMATION_UPDATE.json',args)
print('Actual V5 handoff and compact supervised contract recorded')
