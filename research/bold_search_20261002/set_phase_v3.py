from datetime import datetime
from common import ROOT,read,write
stage=ROOT/'function_space_v3'
write(ROOT/'CURRENT_PHASE.json',dict(phase=str(stage),controller=str(stage/'controller.py'),
    driver=read(stage/'DRIVER.json'),prior_phases_completed=True,
    previous_review=str(ROOT/'next_mechanisms_v2/FEEDBACK_REVIEW.json'),
    new_phase_tests=read(stage/'TESTS.json'),updated=datetime.now().astimezone().isoformat(),status='running'))
latest='LATEST PHASE: function_space_v3. Actual 17 implementation checks passed, independently frozen and launched. Prior next_mechanisms_v2 completed normally: 24 inner/12 unique blind, 0 failures, no gains over actual own parents; Gaussian and stronger diagonal controls exact. Do not restart completed drivers. CURRENT_PHASE.json plus current REPORT are authoritative. Run D:/AI+钢铁/research/bold_search_20261002/function_space_v3/controller.py snapshot first; verify own DRIVER identity and logs. Read this stage PROPOSAL and new results, compare actual additive/global-field controls, old Gaussian/additive ANOVA, fixed100 GP/head-only tangent controls. Exp-linked field outputs are not globally strict second-order functions; Nyström ANOVA is an approximation; empirical parameter tangent is not infinite-width theorem reproduction.\n\n'
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf-8')
(ROOT/'SUPERVISOR.txt').write_text(latest+old,encoding='utf-8')
(stage/'SUPERVISOR.txt').write_text(latest+old,encoding='utf-8')
args=read(ROOT/'AUTOMATION_UPDATE.json')
args['prompt']='''最新实际阶段覆盖：function_space_v3已17项工程测试通过、独立冻结，driver6016 created1790878606.077042于02:16实际启动。先读CURRENT_PHASE.json和该阶段PROPOSAL/SESSION，再运行其绝对controller.py snapshot，核对自己的DRIVER身份/日志；阶段可能有限正常结束，不能假设仍训练或恢复正常结束driver。新结构是FIT字段图+局部Attention、全字段低阶ANOVA Nyström协方差、有限网络参数Jacobian函数协方差（不同于旧input-Jacobian检索）。保留每线两个实际父控制，旧Gaussian、固定100 GP必须逐位核验。切线FIT教师可能记忆噪声，原689仍不入探索。读取新完成metrics/curves、真实父子/回放后维护reviewed_jobs和有实测证据因果提案，有效失败当轮改变机制；不把未完成提案或参数旋转称模型自研究。首两阶段均已正常结束：27inner+15blind，24inner+12blind，0失败；均无可推广新提交。next_mechanisms_v2的GrowNet各fold回退stage0、crossfit更弱、WMAPE核没超Gaussian，证据已读/入reviewed，禁止重启8368/33512。下面所有旧阶段的启动描述视为已完成历史，以最新文件覆盖。当前任务持续到10月2日22点，其他AI完全保护。\n\n'''+args['prompt']
write(ROOT/'AUTOMATION_UPDATE.json',args)
print('Third phase pointer and latest supervisory instructions prepared')
