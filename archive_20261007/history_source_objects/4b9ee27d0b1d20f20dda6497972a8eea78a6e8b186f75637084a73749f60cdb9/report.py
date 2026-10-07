"""Generate an honest status/closeout report from immutable local records."""
import json
from pathlib import Path
import runner
import summarize

ROOT = Path(__file__).resolve().parent
summarize.summarize()
snapshot = runner.snapshot()
summary = runner.read(ROOT / 'LOCAL_SUMMARY.json')
is_closed = snapshot['closed']
lines = ['# 钢铁2：2026年10月1日研究记录', '',
         '状态：' + ('截止时间已结束' if is_closed else '进行中，截止北京时间20:00'), '',
         '官方最高96.513只归档。以下均是重复开发划分的同fold本地比较，不能替换官方成绩。', '',
         '|实验|三折完成|相对本地T2平均分差|相对本地W07b平均分差|', '|---|---|---:|---:|']
for s in summary['summaries']:
    lines.append('|{}|{}|{:+.6f}|{}|'.format(s['experiment_id'], '是' if s['completed'] else '否',
                 s['mean_delta_T2'], '{:+.6f}'.format(s['mean_delta_W07b']) if 'mean_delta_W07b' in s else '缺匹配证据'))
lines.extend(['', '真实队列状态：' + json.dumps(snapshot['counts'], ensure_ascii=False), '',
              '首轮发现：冻结后K3相对同权重K0有局部收益，但完整函数压缩仍有较大的父模型差距；因此转为保留父预测起点、从官方训练输入重建中学习特征，再进行残差PC。加性/少量正交交互残差没有可靠收益，转为联合邻域及名义铁口条件函数。', '',
              '本地验证使用复制后的嵌套父产物；全部改动、模型与曲线保存在本目录。测试通过只证明工程边界，不代表科学增益或官方认可。', '',
              'B05进一步显示条件中心/尺度监督的训练-选择差距，以及真实辅助函数敏感度未被残差树利用。已据此切换B06直接平滑时长函数、所有字段低秩交互和Attention门控交互，不继续已失败配方参数轮换。最新因果记录见B05_FEEDBACK_REVIEW.json，实际训练状态见SNAPSHOT.json。', '',
              'B06交互函数能降低训练误差，开发选择仍未形成稳定收益。B07改为直接监督联合目标密度能量，并比较Attention/独立编码的联合latent-target PC与边缘中位数读出；最新因果记录见B06_FEEDBACK_REVIEW.json。训练内参考噪声只作密度估计，没有外部数据或新增观测标签。', '',
              'B07联合密度监督的能量与目标确实运动，但三个配置九fold没有可靠收益。B08转为重建缺失的折内W07训练OOF/内部selection教师，三个任务是父模型准备，不是新候选效果。旧W07外层参考仍是合法比较，但不足以支持W07子模型拟合；每次拟合子集内重新构建19成员与校准，禁止旧全量产物替代。最新原因见B07_FEEDBACK_REVIEW.json及proposals/B08_missing_nested_W07_origin.json。', '',
              'B08三折嵌套教师已完成并重新审计，外层与旧W07逐数值一致；不计为候选收益。B09把物理LAD误差反传穿过联合K3轨迹，Attention/独立PC和Attention直接读出控制使用实际W07折内老师；效果尚需结果验证。最新证据见B08_PARENT_PREPARATION_REVIEW.json。T2/W07/实际父比较分别计算，禁止把W07父差标成T2增益。', '',
              'B09已完成三配置九fold，真实K3物理反馈仍未解决训练/选择差距，三个同W07父平均均为负；停止该配方。B10改为训练残差符号/幅度的类别分布、有序累计阈值和联合Iron/Time类别边缘化，再按中位数读出。新机制效果未知，真实状态以队列为准。C052的K诊断是同权重替代推理控制，实际性能仍按amortized读出评分。', '',
              'B10三个残差分布配置九fold也已完成并审阅，同W07父平均均负。B11改变信息表示，逐个重放19个合法折内专家和actual baseline形成20维函数差异；只用本目录已缓存拟合子集权重，build=False禁止静默补训。三个任务是表示准备，不是新模型收益。原因和下一步契约见B10_FEEDBACK_REVIEW.json及NEXT_HYPOTHESES.md。', '',
              'B11三个表示准备已完成并审计，20维专家函数差异来源与每个嵌套teacher的缓存identity相符。B12的Attention/独立联合PC及直接读出控制改为从真实函数差异学习，原始数值字段不输入模型，仅保留名义铁口。这是新表示上的学习机会，尚无新性能结论；完整原因见B11_FUNCTIONAL_REPRESENTATION_REVIEW.json。', '',
              'B12三个函数差异学习配置九fold已审阅，同W07父平均分差分别为−0.000475、−0.000278、−0.000682；训练误差下降但选择恶化，不能称收益。B13转为在当前fit子集实际训练过的专家内部增加跨通道Attention、双线性交互，以及Attention联合PC。原专家冻结，新增读出零初始化，成员系数由原W07角色公式确定；每个selection/refit初始权重均逐一验证query排除。37项测试仅工程检查，新机制性能未知。', '',
              'B13已完成并审阅：真实fit-local专家通道内Attention平均+0.000182、双线性两adapter seed六fold平均+0.000988、Attention联合PC平均+0.000159，均相对各自同W07本地父。双线性六fold均微正，但量级非常小、dev反复使用，不能称可靠官方增益。C063结构已冻结。历史confirmation的T2/W07教师于19:30:05重建完成，耗时55分58秒，晚于19:30新训练截止；两个确认任务从未启动，已取消，确认收益仍未知。输入边界已审计，不能将准备当确认成功。该分区以前使用过，不是未触碰留出。41项测试只证明工程边界。收尾草稿及LOCAL_ONLY研究证据包已保存，没有完成全量训练的新候选提交包。', '',
              '候选尚需冻结配置后额外确认和全量合法重训，不能把折模型直接用于竞赛测试。没有新验证候选时保留96.513部署包，不伪造新提交件。'])
path = ROOT / ('FINAL_REPORT.md' if is_closed else 'PROGRESS.md')
path.write_text('\n'.join(lines) + '\n', 'utf-8')
runner.save(ROOT / ('FINAL_STATE.json' if is_closed else 'PROGRESS_STATE.json'),
            {'snapshot': snapshot, 'local_summary': summary, 'official_best_archived_only': 96.513,
             'new_official_result': None, 'other_research_directories_modified': False})
print(json.dumps({'report': str(path), 'closed': is_closed, 'counts': snapshot['counts']}, ensure_ascii=False))
