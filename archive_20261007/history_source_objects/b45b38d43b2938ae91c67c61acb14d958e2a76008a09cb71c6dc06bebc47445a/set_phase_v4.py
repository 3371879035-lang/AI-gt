from datetime import datetime
from common import ROOT,read,write
stage=ROOT/'t2_offset_v4'
write(ROOT/'CURRENT_PHASE.json',dict(phase=str(stage),controller=str(stage/'controller.py'),
    driver=read(stage/'DRIVER.json'),prior_phases_completed=True,
    prior_actual_jobs=128,counts_include_controls_and_refits_not_independent_models=True,
    previous_review=str(ROOT/'function_space_v3/FEEDBACK_REVIEW.json'),
    new_phase_tests=read(stage/'TESTS.json'),updated=datetime.now().astimezone().isoformat(),status='running'))
latest='LATEST PHASE: t2_offset_v4. Independent actual T2 source/cache/weights/row-exclusion audit valid=true in T2_BASE_AUDIT.json; 5 model tests passed and own augmented FIT/query data bound exactly to canonical raw features, targets, IDs and actual means. Sources independently frozen and driver23544 created1790880110.1948087 launched at02:41. Run this controller snapshot first. Prior function_space_v3 completed normally: 27inner/23unique blind with 0 failures; all50 jobs reviewed, own Gaussian/GP controls exact. Tangent outer vs own actualGP -0.0083254486, pair Attention +1.2826691 vs weak additive but -.6757155 vs actualT2; ANOVA no actualGaussian gain. Do not restart any completed driver. V4 changes supervision to true row-excluded T2 dual-output log residuals and actual mean function, not another weakGP/seed sweep. Full2754 OOF/full322 T2 model/runtime artifacts exist and were independently audited. Full residual refit and runtime wrapper/ZIP have not been done yet.\n\n'
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf-8')
(ROOT/'SUPERVISOR.txt').write_text(latest+old,encoding='utf-8')
(stage/'SUPERVISOR.txt').write_text(latest+old,encoding='utf-8')
args=read(ROOT/'AUTOMATION_UPDATE.json')
args['prompt']='''最新实际阶段覆盖：t2_offset_v4已5工程测试通过、实际T2 source/weights/cache/data排除审计T2_BASE_AUDIT.json valid=true、独立freeze，driver23544 created1790880110.1948087于02:41启动。先读CURRENT_PHASE.json、stage PROPOSAL/SESSION/DATA_MANIFEST/T2_BASE_AUDIT，再运行绝对controller.py snapshot核对自己的DRIVER身份/日志，不重复启动。v3已27inner+23blind正常完成0失败，所有50结果/代表曲线实际读完写reviewed，currentGaussian/固定100GP精确控制通过；tangent outer平均对自己的GP -.0083254486，fieldpair对weak additive+1.2826691但对actualT2-.6757155，ANOVA没超actualGaussian，不推广。前三阶段128实际任务含控制/盲refit，不是128种独立新模型；均无新promotable ZIP，不能用weakcontrol gains宣传。
V4改变为actual T2 mean与row-excluded dual-target log(y/base)残差，随机head/共享parameterJacobian/conditionedIMQ解析function prior，不训练噪声residualteacher。每worker原22字段+两个actual合法T2预测，fit来自selection_train_oof/train_oof、query来自selection_valid_pred/valid_pred；父控制应与matchedT2双输出逐位一致。审计24canonical/264weights、20fullteachers/220weights及source/data hashes通过；query从support排除、full2754 OOF覆盖一次；历史recipe/epoch来自复用开发数据须明示。model无法自己证明最后2列来源，不得无审计换cache。
已有全量2754两个目标OOF=research/full_export_top5_20261001/teachers/fit_oof{0,1,2}/prediction.npz，按query_ids从data/official_train.npz重组；不用fullteacher训练行自身预测。full322mean源=models位于teachers/full_test/restricted_bank/canonical_fits/cc425190b70073a873f648bc/models，同源source/t2/canonical_source/runtime.py，详细audit含hash；模型fresh forward Time逐位、Iron<=2.5e-10漂移。科学候选仍需自己inner freeze后blindouter、真实full residual fit、runtime包装、离线fresh322推理/CSV与ZIP检查，源码自足冷训路径和来源证据。不能拿现成T2 ZIP冒新候选。V4准备X/x schema错误已在任何训练前修复留V4_PREPARE_SCHEMA_REPAIR，未当效能失败。
完成新阶段亲自读全部metrics/代表curves、actualT2父子和POLICY_REPLAY，维护reviewed_jobs/有实测因果proposal，有效负结果转实质监督/结构/表示，不复扫清楚失败/seed；inner正而outer负需如实诊断漂移。可以继续有依据独立线；子树模型仅有限语法内真实inner Bayesian反馈选择structural arms，不能声称完整Dream/RRSI或策略已提升。所有此前阶段启动描述视为正常结束历史，以最新文件覆盖。\n\n'''+args['prompt']
write(ROOT/'AUTOMATION_UPDATE.json',args)
print('Current actual T2 residual phase and supervision prepared')
