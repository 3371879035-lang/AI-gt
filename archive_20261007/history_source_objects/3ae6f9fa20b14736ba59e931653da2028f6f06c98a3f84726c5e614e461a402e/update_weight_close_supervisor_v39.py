"""Keep heartbeat at completed actual stage, not a stale training description."""
from common import ROOT,read,write
old=(ROOT/'SUPERVISOR.txt').read_text(encoding='utf8')
anchor='监督本对话 D:\\AI+钢铁 的10月2日研究'
tail=old[old.rfind(anchor):]
prefix="""最新root闭环：weight_distribution_origin_v39正常完成45inner+41unique blind、0fail，driver14848正常结束不重启。独立audit4260正常完成86artifact/source/data/model/pred/CURVES/STAGES hash/saved inference/双metric、全部selectedbank moments和完整函数decode重解、9训练前固定inner完整FIT轨迹及tensors exact；root亲读全部45inner指标/27new完整checkpoint摘要、27newouter双metric/实际强父子/replay，ROOT_CURVE_INTERPRETATION/reviewed_jobs完成。总2315actualuniquejob已review含controls/refits不是2315算法。Audit外部identity读取晚于正常退出，真实creationtime未记录；AUDIT_LAUNCH_METADATA_REPAIR已如实保留已知PID/源码/完成标记、不伪造identity、0重复审计/训练。下一个audit在自己main开始就写identity再工作。旧正常finite完成不恢复。

V39 dev0/dev2全部18newTime选0，dev1九分支选2/16，小inner信号在冻结outer对strong均负约-.0061到-.00793。Expanded averaging虽改善matched ordinary selected continuation但仍负强父，不能推广。参数均值/完整函数均值/8antithetic积分在实际bank曲线非常接近；state/variance/完整函数确实变化，不是inactive/实现错，不证明exactlinear或posterior。十八actualV12 ordinary inner/outer pred/ID/step/fullCURVES exact、六森林/T2和每new inner endpoint/bank同配对已盲gate先truth。winner三fold对strong0全部继承旧父，static/learned15armterminal相同不宣传policy提升。不扫window/rank/covscale/drawcount/lr/seed/epoch，不出新ZIP。

最新GROUP_RISK_ORIGIN_PROPOSAL仅不同监督风险提案，完整source/tests/freeze/train未做，当前无NN在训。Primary Sagawa GroupDRO eq3-4/7 Algorithm1及作者compute_group_avg/compute_robust_loss已读，四本task目录窄查无explicit GroupDRO，不冒全历史首次。FIT_SPOUT_RISK_DIAGNOSTIC只读实际innerFIT：真实spout1/2近乎均衡，group2基准绝对Time/globalFITunit误差三fold略高，不证明rare group、测试shift或失败原因。下一半小时落实same-FIT实际T2 ordinary continue/expand/hidden与fixed equal-real-spout risk/adaptive detached exponential worst-spout risk对照；eta_q1固定不扫。group真实官方spout而非teacher size/匿名时序；grouploss只FIT，global单位只FIT；q更新无梯度后weighted group loss更新theta，缺组显式present normalization且保留q，属于finite minibatch adaptation，无论文收敛保证且可能伤平均WMAPE。先数学simplex/ratio/gradient/缺组/单组identity，FIT label/role隔离、冻结reference/归一化、完整round10/oldIron/save-load、实际ordinary fulltrajectory控制后独立freeze动态并行；不能把提案称模型在训。任务仍22点验收，下一短检查实现有依据的新机制，不因本轮无提升结束整体研究。

""".replace('\n+','\n')
(ROOT/'SUPERVISOR.txt').write_text(prefix+tail,encoding='utf8')
a=read(ROOT/'AUTOMATION_UPDATE.json');a['prompt']=prefix+tail;write(ROOT/'AUTOMATION_UPDATE.json',a)
publisher=(ROOT/'publish.py').read_text(encoding='utf8').replace("AGG={","AGG={'GROUP_RISK_ORIGIN_PROPOSAL.json','FIT_SPOUT_RISK_DIAGNOSTIC.json',")
(ROOT/'publish.py').write_text(publisher,encoding='utf8')
print('Latest completion and pending new supervised risk recorded; automation remains useful until22:00')
