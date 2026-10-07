"""Hand off a tested finite score-supervision phase to periodic review."""
from datetime import datetime
from common import ROOT,read,write
stage=ROOT/'score_supervision_v6'
write(ROOT/'CURRENT_PHASE.json',dict(phase=str(stage),controller=str(stage/'controller.py'),
    driver=read(stage/'DRIVER.json'),status='running_at_handoff_check_REPORT_for_current_status',
    prior_all_184_jobs_completed_and_reviewed=True,
    counts_include_controls_and_blind_refits=True,engineering_tests=read(stage/'TESTS.json'),
    previous_review=str(ROOT/'structured_residual_v5/FEEDBACK_REVIEW.json'),
    updated=datetime.now().astimezone().isoformat()))
prefix='''最新阶段覆盖：score_supervision_v6已6实际工程tests通过、独立源码freeze，driver37020 created1790882706.0079353于03:25启动有限run。优先该controller绝对snapshot；若随后REPORT正常完成不要恢复/重复启动。current新机制是Time残差sign二分类分区与Iron/Time四状态共同分区，叶子仍用不同FIT行的原单位经验CDF中位数。实际V5 magnitude-Time及dual两controls同data/seed/recipe/count保留，controller要求全部6inner预测/步数逐位复现；各折更强历史结构先由自己的inner选定再blindrefit，比较新winner对该actualprevious winner，不仅弱T2。未测或半批不可宣称完成。
前五阶段184actualjobs都正常完成0fail且已亲自review，包含controls/refits不是184独立模型。V5的30inner12uniqueouter/42allhash均已读，9actualT2inner+9outercontrols全逐位相同：honest-median matchedouter+.0016182302（+.00226966,+.00258503,0回退）；conditionedIMQ+.0002355054（单折微正，其余回退）；L1六FIT改善但selection下降，全回退，不续扫其参数。V5 FEEDBACK/代表曲线/reviewed已保存，POLICY_REPLAY learned/static末值相同，未证明策略优越。
重要边界：森林分半只conditional on frozen合法T2OOF值，早前teacher可能用其他角色FITtruth，不能宣称end-to-end理论honesty或无过拟合。V6 Gini是实际分类分区监督代理，不是精确GRF quantile score。C063_CONTROL_AVAILABILITY审计research和用户Desktop包仅能匹配C063 ZIP/CSV身份；暂缺冻结source/recipe/W07 ancestry或samefold缓存，GitHub无认证404不证明repo不存在。新结果只可称对actualT2/actualmagnitude比较，不能冒称超过官方C063。可用已授权Git认证读immutable远端对象找合法C063工程，保护checkout/index/其他工作区，禁止从测试CSV反推或访问钢铁1/2。

'''
args=read(ROOT/'AUTOMATION_UPDATE.json')
prompt=prefix+args['prompt']
# This one latest-phase prefix is authoritative; old launch descriptions are history.
(ROOT/'SUPERVISOR.txt').write_text(prompt,encoding='utf-8')
(stage/'SUPERVISOR.txt').write_text(prompt,encoding='utf-8')
args['prompt']=prompt;write(ROOT/'AUTOMATION_UPDATE.json',args)
print('Actual V6 handoff recorded; normal-completion checks remain authoritative')
