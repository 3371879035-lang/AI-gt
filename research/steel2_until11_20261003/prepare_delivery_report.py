"""Prepare self-contained handoff; keep closure status explicitly pending."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib
ROOT=Path(__file__).resolve().parent
def main():
    s=json.loads((ROOT/'CURRENT_STATE.json').read_text('utf-8'))
    assert s['execution_counts']['completed']==106 and s['reviewed_completed_jobs']==106
    assert not s['execution_counts']['running'] and not s['execution_counts']['queued']
    text='''# 钢铁2独立CPU结构研究交付记录（2026-10-03 11:00检查点）

目前106个正式job全部完成并审阅，没有得到可推荐的新提交候选，也没有新的官方成绩。已有官方最高E235=96.5136只用于归档。本报告准备时控制器仍健康空闲；它按设置于北京时间11:00停止新增训练并自行退出，最终退出确认以SESSION_CLOSED.json和收尾快照为准。此报告不提前宣称已停机或已删除监督。

## 结果范围与证据

106是配置×划分的执行次数，不是106个独立发现。主要比较两个已反复使用的dev划分，同seed261003；全部为LOCAL ONLY。匹配父是每fold合法重建的W07，不能把本地分数和官方分数相减来宣称官方增益，也没有未触碰留出的新验证承诺。

本地完整记录在jobs/、snapshots/、results/、artifacts/、DISPATCH_LEDGER.json、REVIEW_LEDGER.json、reviewed_jobs.json与reviews/。CURRENT_STATE.json给出106项聚合结果；每个result绑定源码、划分、父recipe和预测、模型及曲线哈希。工程门槛、数值证书和保存加载一致，分别证明实现执行、指定目标的数值求解和该模型可复现，均不自动证明泛化或组委会验收。

## 这轮深挖实际改变了什么

- 从独立分层交互、可微局部仿射和Attention联合预测编码，深挖到了原专家body/公共decoder、辅助监督边界、实际风险验收、完整19专家函数、严格当前fit OOF及teacher服务图。失败配方按实际结果停止，没用种子/学习率轮换包装新结构。
- B13完整独立data-aware双目标网络真正完成256-cycle训练。fit风险可降到约0.001，但inner/outer明显弱于W07；完整执行39.6–46.7秒。更深拟合不是未算完，GPU本身也不消除这种泛化差距。
- B14精确physical LAD可变投影body、B15互补半块cross-transfer确实学习并接受风险下降步，仍输强父。B15完整warm/body已见全fit标签，不称honest OOF。
- B16完整19教师的各自排除块physical HEAD切向校准完成4正式job。12求解证书全过，两fold内部均选stage1，但对精确zero控制分差−0.01894549/−0.01370408，对同fold W07−0.02314158/−0.01036347。教师自己的校准误差降，平均服务委员会误差升，当前独立校准/平均服务配方停止；不扫rank/lambda/seed。
- 最后加入GMDH启发的独立构造多项式DAG。先发现全字段affine incumbent阻止二元primitive继续组合，实际修正拓扑进度判定；随后发现前层筛选永久丢弃raw字段，实际保留raw访问。三代源码/工程记录分别保存，没有改旧字节。第三代真实服务四层多项式，完成B17四正式job。

## B17的真实效果及失败原因

| 指标 | dev0 | dev1 |
|---|---:|---:|
| 递归版对flat本地分差 | +0.68137173 | +0.54556582 |
| 递归版对W07本地分差 | −1.95180172 | −2.12585193 |
| 递归版fit Time MAE（秒） | 9.75510 | 9.99502 |
| 递归版outer Time MAE（秒） | 9.88023 | 9.92537 |
| 匹配W07 outer Time MAE（秒） | 4.83525 | 4.51941 |

这次确实学到了新函数，raw访问恢复后内外都显著优于弱flat控制。但fit与outer误差接近、都约为强父两倍，说明当前直接raw二元quadratic构造起点拟合能力不够有竞争力。它不是只差更多迭代，不能以weak-control进步当提交候选。停止此固定配方，不继续宽深/ridge/seed扫描。raw访问、候选机会和有效容量共同变化，因此不把控制差完全归因某一个字段。

11个可执行synthetic contracts与2个描述性observation通过。工程两arm各完成真实原worker selection→refit及同/新进程bitwise冷加载；正式job再验证自己保存加载。工程只解码训练行目标，outer为NaN不评分；正式worker则在固定算法选择/refit后读取outer目标作最终评价，不能混淆这两种边界。算法内部regularity标签训练拓扑和停止，不能称未触碰验证。最后工程实耗约1.29秒，4正式job各约0.25–0.71秒。

## 可以交付什么

没有新候选ZIP。本轮完整离线实验模型保留在artifacts/用于复核，不把明显失败模型拼成比赛票，不把已有旧冠军重新命名成新成果。B17核心源码为line_mechanism/constructive_polynomial/raw_retention/gmdh_model.py，源码SHA256=ced1946affa4aa6d3753c2fbd703e5bcc42b1dd5b0468f6ef09777239be0e0d5；正式snapshot source hash=b4f3dfd94b3cca91a9a000251acf9f27f8e2328b39234542faa9ee6c177e7e50。

可行动的下一机制必须改变函数坐标/物理link或建模起点；最后限定source/history提案审计记录在line_mechanism/constructive_polynomial/PHYSICAL_LINK_NEXT_PROPOSAL.json（存在时）。这是待研究假说，未实现、未训练、未冻结，不能称新候选。普通log transform和raw skip已有历史覆盖，必须明确对比旧实际图，不能用换名重新启动。

## GPU、研究策略与数据边界

GPU由用户自行租借，本任务没有租用或启动GPU/云端。CPU_GPU_HANDOFF.txt给出当前交接；gpu_handoff/GPU_HANDOFF.md是72源码/84job旧时点耗时与依赖审计，不是GPU执行记录。现有完整19模型依赖canonical/cache/source绝对路径及合法fold teacher/calibration，迁移要复制/验证依赖并区分同设备bitwise复现与跨设备数值兼容。B17生产模块只需NumPy与标准库，Iron仍来自匹配父，所以独立模块不等于完整比赛交付包。

Dream-RSI/RRSI方面，research_policy实际管理分支预算、失败recipe排除和只见历史前缀的replay；假说和源码仍由当前Codex读反馈设计。这不是完整论文复现或模型任意自写代码系统，不能承诺靠策略升级达到96.53。策略能减少重复，不能替代适合数据的表示、监督和验证。

只使用已复制官方训练及合法fold父，原始数据身份和复制SHA见INPUT_PROVENANCE.json。dataset.npz SHA=bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841。当前没有新增官方数据下载或额外标签。历史44版本/41内容绑定只作谱系、宏观优先与互补性；不做隐藏标签反推、回执拟合或逐行修正。未使用query标签fit/teacher/epoch/calibration、部署全量teacher验证、外部数据/权重、虚构时间序列、RL、收费API或自动比赛上传。只读审计不能代替组委会最终接受；不笼统保证任何旧未审材料官方合规。

其他AI进程、钢铁/钢铁1目录和Git HEAD/index未修改、暂停或停止。CPU动态并行，每worker1线程并保留5GiB及2逻辑核。已保留工程读取布局/fixture/元数据失败及修复证据，没有把实现无效运行当效果失败。

## 保存与收尾

本地根目录：D:\\AI+钢铁2\\research\\20261003_until11。
远端分支：codex/steel2-until11-20261003。只发布源码与精简聚合，不发布原始行、标签/预测、显式world索引、实际模型权重或含拟合系数的完整曲线。最新推送是否成功和commit见PUBLICATION_STATE.json。远端用Git-data接口独立分支更新，未切换其他任务的本地HEAD/index。

11:00后不开始新训练；仅完成已有任务和证据收尾。控制器全部退出确认、最终发布核验后，只删除本任务监督2-10-3-11，不操作另一AI的cpu-10-3-11。
'''
    (ROOT/'FINAL_REPORT.md').write_text(text,'utf-8')
    handoff=f'''2026-10-03 北京时间交付前快照：106正式job全部完成/root审阅，无queue/在训，无新候选或官方收益。
本地完整报告：{ROOT / 'FINAL_REPORT.md'}。
B16完整19 held-head修正学到但失去exactzero及W07；B17 raw保留多项式图真实4层，对flat+0.68137/+0.54557，对W07-1.95180/-2.12585。前者transfer失败，后者fit约9.8s仍弱，不可将两者当GPU未跑够。
本任务没有GPU/云端执行。GPU_HANDOFF.md是72source/84job旧时点审计；迁移完整19需teacher/baseline/source/cache重定位、身份验证、精度及合法fold边界检查。B17是NumPy+JSON，但Iron父依赖仍在，不是比赛包。
GPU可缩短适当新机制计算，不能据现有证据承诺提升泛化。最后physical-coordinate提案如存在仅source/history状态、未实现或训练；11:00后本任务不新开。
控制器现健康空闲，将按11:00期限自然退出；收尾确认SESSION_CLOSED/最终snapshot后只删除2-10-3-11。其他AI/监督/Git HEAD/index未碰。
'''
    (ROOT/'CPU_GPU_HANDOFF.txt').write_text(handoff,'utf-8')
    print(json.dumps(dict(status='DELIVERY_PREPARED_CLOSURE_PENDING',completed=106,new_candidate=False,time=datetime.now(timezone.utc).isoformat())))
if __name__=='__main__':main()
