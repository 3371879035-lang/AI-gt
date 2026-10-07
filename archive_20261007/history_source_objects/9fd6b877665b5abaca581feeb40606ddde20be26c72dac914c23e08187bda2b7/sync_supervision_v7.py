"""Bind this task's half-hour monitor to current immutable sources and outcomes."""
from datetime import datetime
from common import ROOT, read, write, sha

phase = ROOT / 'tensor_origin_v7'
driver = read(phase / 'DRIVER.json') if (phase / 'DRIVER.json').exists() else None
finished = (phase / 'REPORT.json').exists()
counts = dict(inner=len(list((phase / 'results').glob('inner_*/RESULT.json'))),
              outer=len(list((phase / 'results').glob('outer_*/RESULT.json'))),
              failed=len(list((phase / 'results').glob('*/FAILED.json'))))
write(ROOT / 'CURRENT_PHASE.json', dict(
    phase=str(phase), controller=str(phase / 'controller.py'), driver=driver,
    status='completed_review_required' if finished else 'launched_check_actual_snapshot',
    actual_counts_at_handoff=counts, prior_all_209_jobs_completed_and_reviewed=True,
    counts_include_controls_and_blind_refits=True,
    engineering_tests=read(phase / 'TESTS.json'),
    frozen_session_sha256=sha(phase / 'SESSION.json'),
    previous_review=str(ROOT / 'score_supervision_v6/FEEDBACK_REVIEW.json'),
    production_export_preparation=str(ROOT / 'full_export_v7'),
    updated=datetime.now().astimezone().isoformat()))
contract = r'''监督本对话 D:\AI+钢铁 的10月2日冲第一研究，至北京时间22:00验收。每半小时短检查，不循环等待或频繁轮询。用户今日3次提交机会由本人决定，不自动上传。只用D:\python\python.exe -X utf8 -B。本条id10-1-20；D:\AI+钢铁1、D:\AI+钢铁2、dream-rsi-2及所有其他AI进程禁止访问/干预，不枚举其他进程cmdline，不修改/停止其他任务。

先读research/bold_search_20261002/SUPERVISOR.txt、SETTINGS.json、CURRENT_PHASE.json及当前phase的reviewed_jobs/PROPOSAL/REPORT。当前tensor_origin_v7已实际9工程checks通过并独立freeze，driver17508 created1790884090.4783168已启动。优先运行该绝对controller.py snapshot，核对自己的DRIVER PID/create/exe/cmdline、logs、RESULT/FAILED/REPORT；可能已经正常结束，完成阶段不得恢复/重跑。前六阶段209actualjobs均已完成且hash/metrics/代表曲线已review，包含controls/blind refits不是209独立结构。V6 sign对actual V5 winner mean-.0051502617，dev2-.0154507852两目标都差，停止该配方。V5森林对actualT2两折小增一折回退+.0016182302，尚未超过C063。

V7新起点：CP separable高阶乘积与functional TensorTrain单字段矩阵core连乘，两种direct全信号及两种T2残差原点。Direct只读取22官方field，物理忽略末2T2slots；residual仅末2合法T2作为输出偏移。不是旧二阶pair或ANOVA核换名，也不是层数/seed轮换。两direct受保护首轮预算，own-inner Bayesian用actual更强历史森林/T2作reward参考，选择两个residual结构先后并吸收下一反馈；两次有限反馈波，停止由语法耗尽，不可说自学stop或完整Dream-RSI/RRSI/任意源码自研究。finite related replay/noise-floor未校准如实披露。全部4新graph独立冻结自己的inner checkpoint后才blindouter；差模型只是诊断不能强称候选。六实际V5 magnitude inner controls须预测/ID/步数全exact，三个outerT2 control须arrayexact；更强previous_winner由owninner固定后blind refit，官方/outer不作reward。

完成新batch亲自读全部RESULT指标、代表CURVES的训练与selection间隙、additive/tensor RMS和rankhead、实际matchedparent、TREE或POLICY_REPLAY，核对source/data/prediction/modelhash；维护phase reviewed_jobs和有实测因果PROPOSAL。失败时改实质函数拓扑、监督、表示或起点，先查历史同构、必要tests独立freeze后排队，不续扫清楚失败的参数/seed/epoch。工程错误先修复排除无效证据，不当模型失败。正在训练无新结果不是效果失败；空余资源可并行有依据不同假说。无新证据且资源满才结束短检查，不循环等。Codex同时诊断实现，本地有限模型吸收自己的真实inner反馈。

只官方train和本地自训T2，无external权重/data/onlineAPI，禁止test反推标签、匿名ID假时序、逐行修正、RL、收费API、租GPU。T2_BASE_AUDIT已验证canonicalsource/264+220weights/24+20fits/ID排除和fullOOF。V4 immutabledata是官方22field+2actualT2means，FIT用row-excluded OOF，query用同FIT教师；每phaseDATA_MANIFEST绑定同hash。Outer/query真值物理不进入worker/teacher/refit/inference/optimizer，inner selection只选checkpoint，fixed必须完全丢弃selection；先freezegraph/epoch再读outer。禁fullteacher充折内teacher。原689确认不进explorationcontroller，dev已重复用须明示。官方96.5134/目标96.53仅用户回执，不参与fit/epoch/校准/reward，不与local相减。C063_CONTROL_AVAILABILITY/C063_REMOTE_SOURCE_AUDIT/C063_ARCHIVE_LINK_AUDIT若存在查看：目前source/recipe/samefold缺口未解决，不用其他五CSV或partialW07冒C063控制，不从testCSV拟合。

动态并行只看整机CPU/RAM，start CPU<75%、freeRAM>4.5GB，max10且<=physicalcores-4，每worker1thread。所有启动记录own PID/create/exe/cmdline；不重复启动，不改运行snapshot，不停他人进程。phase正常完成后可按实测失败证据转下一有限独立机制，不能反复重启完成stage。

并行工程任务full_export_v7准备中。READY.json真实通过后先审代码/工程边界，再freeze准备/固定全2754训练/322infer与verify，不能把尚未训练的路径称submission。合法双目标OOF来自full_export_top5_20261001/teachers/fit_oof{0,1,2}/prediction.npz，按actualquery_ids对齐data/official_train.npz，每行恰一次。无标签测试实际data/official_test_features.npz，不能假造official_test.npz。full322T2模型teachers/full_test/restricted_bank/canonical_fits/cc425190b70073a873f648bc/models，canonical runtime source/t2/canonical_source/runtime.py。fresh独立process直接从冻结模型推理核对cache，head fixedrecipe fullFIT训练、保存加载、twofreshinfer复现，再ZIPonlyresult.csv/322IDs/有限正数/格式校验才可READY_SUBMISSION。V5 time4和dual12只按owninner冻结；后续可扩展真实新来源插件但不能outer挑mix。完整包仍须coldtrain来源/provenance，不以缓存组装冒fresh推理。若C063仍不匹配，完成包如实标actualT2研究风险候选，不能说稳定超过C063。合格不足不凑五个。

20:30优先冻结确认/生产导出；21:00不新开探索训练，已有合理有限线可完成。22:00自足交付报告、真实完整候选ZIP及绝对位置/复现方法/本地限制，没新合格candidate直说。源码与聚合证据按授权隔离Git index、实际remote父快进推codex/bold-search-20261002；保护main HEAD/index/他人脏修改，不发布rowdata/labels/weights/predictions/CSV/ZIP，不强推。rootpublish尚需包含functional_tensor_v7和full_export_v7；phasepublisher推自己的source/aggregate，remote verified才算成功。最后仅暂停10-1-20，不能动dream-rsi-2或延长次日。仅有价值结果、故障、需要用户操作或22点交付通知，其他短检查安静结束。
'''
(ROOT / 'SUPERVISOR.txt').write_text(contract, encoding='utf-8')
args = read(ROOT / 'AUTOMATION_UPDATE.json')
args['prompt'] = contract
write(ROOT / 'AUTOMATION_UPDATE.json', args)
print(dict(phase=str(phase), finished=finished, counts=counts, automation=args['id']))
