from pathlib import Path
from datetime import datetime
from common import ROOT,read,write
stage=ROOT/'next_mechanisms_v2'
write(ROOT/'CURRENT_PHASE.json',dict(phase=str(stage),controller=str(stage/'controller.py'),
      driver=read(stage/'DRIVER.json'),prior_phase_completed=True,
      previous_report=str(ROOT/'REPORT.json'),new_phase_tests=read(stage/'TESTS.json'),
      updated=datetime.now().astimezone().isoformat(),status='running'))
text=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf-8')
prefix='LATEST PHASE: next_mechanisms_v2. First phase completed normally: 27 inner/15 blind, 0 failures, all below actual local T2. Do not restart driver33512. CURRENT_PHASE.json is authoritative. Run D:/AI+钢铁/research/bold_search_20261002/next_mechanisms_v2/controller.py snapshot first. New driver identity is in its DRIVER.json; it may normally finish before a check. Read new stage PROPOSAL/REPORT/OUTER_REVIEW, parent FEEDBACK_REVIEW and REPRESENTATIVE_CURVES_REVIEW. GrowNet stage0 and stagewise, actual stronger diagonal RFM, exact Gaussian are required parents. Crossfit teacher support isolation does not mean final full-FIT coordinate geometry is held-label invariant.\n\n'
if not text.startswith('LATEST PHASE: next_mechanisms_v2.'):
    (ROOT/'SUPERVISOR.txt').write_text(prefix+text,encoding='utf-8')
prompt='''监督本对话D:\\AI+钢铁的2026年10月2日冲第一结构研究，每半小时短检查，今晚北京时间22:00验收；仅本任务10-1-20。先读research\\bold_search_20261002\\SUPERVISOR.txt、CURRENT_PHASE.json、SETTINGS.json、reviewed_jobs.json及当前阶段PROPOSAL/REPORT/OUTER_REVIEW，以文件最新阶段为准。只用D:\\python\\python.exe -X utf8 -B。最新next_mechanisms_v2已17项工程检查通过、独立冻结并启动driver8368 created1790877713.7374766；先运行其绝对路径controller.py snapshot，核对自己的DRIVER.json PID/create/exe/cmdline和日志，不重复启动。第一阶段27inner+15blind已正常结束0失败，TabM/RFM比弱自身控制有进步但全部落后实际T2，Student核未超Gaussian；父子/曲线/因果证据在FEEDBACK_REVIEW.json和REPRESENTATIVE_CURVES_REVIEW.json，已reviewed。不得恢复第一阶段已完成driver33512或将正常有限结束当故障。
新机制为FIT GP起点的逐阶段表示增长与旧弱网络全局纠正、三个独立support教师未见FIT行梯度学习共享/目标专属几何、原单位decoded WMAPE联合核；不是重复参数/seed扫。匹配实际GP stage0/GP-stagewise、较强F_diagonal和Gaussian父版本；后两类旧controls必须逐位复现。crossfit subteacher自身轨迹排除held标签，但最终全FIT坐标统计含全部合法FIT标签，不宣称最终geometry对held标签不变。graph/stage/iteration只own-fold inner选后冻结，再物理label-blind outer。原689确认、outer、官方分不进optimizer/teacher/epoch/policy reward/校准；本地与同划分同recipe历史对比，不和官方分相减。已复用开发折须明示。
Codex亲自读每个完成阶段所有metrics、代表曲线、实际父子、真实POLICY_REPLAY，维护reviewed_jobs和含source/hash的因果proposal；本地Bayesian模型仅在有限机制语法中吸收自己的真实同fold inner反馈选下一分支和branch/batch/stop。不能把固定轮换、提案、未完成任务冒称模型自研究或完整DreamRSI/RRSI；noise-floor未校准、历史views相关如实记录。有效负结果当轮改实质结构/监督/表示/起点，经必要测试独立冻结再排队，不重复清楚失败参数/seed或补两三轮证明。协议错误修复留证不当模型失败。训练未出新结果不是失败；空余资源可并行有依据独立方向。无新证据且无合理假说/资源满才安静结束短检查，不循环等待或高频轮询。
禁止访问干预D:\\AI+钢铁1、D:\\AI+钢铁2、dream-rsi-2及任何其他AI进程。只查全机CPU/RAM和本任务记录身份；动态worker每个1线程，启动CPU<75%/freeRAM>4.5GB、最多10并保留物理核余量，不修改在训snapshot。只官方训练数据和自训练权重，无外部数据/预训练、隐藏测试反推、匿名ID假时序、逐行修改、RL、收费API、云GPU、比赛自动上传。官方96.5134与第一96.53只作用户回执/目标记录，三个提交机会由用户决定。激进结构有预算但不能承诺保证第一。
20:30优先冻结、确认与真正全量2754训练/322测试导出/冻结模型独立复现，21:00后不新开探索；分折研究模型不能充提交候选。22:00给自足报告、完整证据及适当核验ZIP和绝对位置，没有合格新ZIP直说。结束仅本任务并核对进程身份，源码精简聚合用隔离Gitindex推codex分支，保护main和他人脏修改，不公开行级数据/标签/模型/CSV/ZIP。publisher必须加入新的有限阶段而非只root；remote_verified才算发布。最后仅暂停10-1-20，不动其他自动任务、不延长次日。只有有价值结果、故障、需操作、验收通知，其余安静结束。'''
write(ROOT/'AUTOMATION_UPDATE.json',dict(id='10-1-20',mode='update',kind='heartbeat',
    name='钢铁原目录10月2日冲第一研究与22点验收',prompt=prompt,
    rrule='FREQ=HOURLY;BYMINUTE=0,30;BYSECOND=0',status='ACTIVE',
    targetThreadId='01a0f1fb-dd72-7b92-b02c-2b941c6c8157'))
print('Current-phase metadata and automation prompt prepared')
