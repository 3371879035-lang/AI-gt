from pathlib import Path
import hashlib, json
from datetime import datetime, timezone
import fitz

out = Path(__file__).parent
base = Path(r'D:\AI+钢铁\work\repro')
names = ['附件1：-AIC-产业命题赛（AI＋钢铁）竞赛规则.pdf', '附件2：产业命题赛（AI＋钢铁）复赛作品提交要求.pdf', '关于举办第八届全球校园人工智能算法精英大赛产业命题赛道（AI＋钢铁）复赛的通知.pdf']
sources = []
for name in names:
    p = base / name
    doc = fitz.open(p)
    sources.append({'path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(), 'pages': len(doc)})
report = {
    'checked_at_utc': datetime.now(timezone.utc).isoformat(),
    'status': 'local_pdf_and_live_official_website_verified',
    'sources': sources,
    'official_rule_url': 'https://www.aicomp.cn/tracks/tracks-6/4177.html',
    'official_round2_notice_url': 'https://www.aicomp.cn/notice/notice-3/5248.html',
    'render_verified': str(out / 'rules_high_furnace_page40.png'),
    'explicit_rules': [
        {'clause': '十一(一)2', 'pdf_physical_page': 42, 'printed_page': 40, 'quote': '禁止通过人工逐条修正测试结果。'},
        {'clause': '十一(一)3', 'pdf_physical_page': 42, 'printed_page': 40, 'quote': '禁止使用未来信息、测试标签泄露信息或通过测试集反推标签。', 'live_web_lines': [231,238]},
        {'clause': '十一(二)1-2', 'pdf_physical_page': 43, 'printed_page': 41, 'summary': '仅赛事官方数据；禁止外部数据训练得到的预训练权重；允许开源算法、代码与基础依赖。'},
        {'clause': '十三(四)4', 'pdf_physical_page': 44, 'printed_page': 42, 'quote': '若代码与结果无法复现，赛事方有权取消成绩或奖项。'},
        {'clause': '十六(二)/(五)', 'pdf_physical_page': 45, 'printed_page': 43, 'summary': '禁止数据/标签泄露、伪造结果、非授权数据等作弊；同时要求指定环境复现，二者为分别要求。'},
        {'clause': '复赛通知二(三)', 'notice_pdf_physical_page': 2, 'summary': '每天5次，取复赛最高成绩；结果复现审核。更具体的复赛通知优先于赛题旧段落中的最后一次表述。'}
    ],
    'distinctions': {
        'historical_score_direction_or_model_feedback': '未找到禁止记录和比较真实模型历史官方分数、用其指导正常研究方向/最终方案选择的明文；不可把本任务过去不进入reward的隔离约定冒称赛事禁令。',
        'adaptive_global_score_fitting': '同一有限隐藏测试集上的反复自适应选择存在过拟合风险；是否构成违规要看方法是否实质在反推标签/逐条修正/使用禁数据，不能一概等同正常方向反馈。',
        'hidden_label_recovery_from_score_oracle': '利用测试预测与评分反馈反推出隐藏测试标签属于十一(一)3明文禁止范围。把恢复标签用于训练、再输出可运行可复现模型并不能消除标签来源违规。',
        'reproducibility': '完整训练/推理可复现是必要工程要求，不替代算法和数据来源约束。',
        'bracketing': '只有总WMAPE或总分不能确定每一行历史预测在真值哪一边；模型预测包络不自动成为真实值区间。'
    },
    'search_limitations': '主办方网站主规则与复赛通知已核对；搜索未检索到用户曾提及的10月2日撤销通道单独通告，且无法读取未提供的官方答疑群新消息。不声称已覆盖全部群公告。',
    'no_hidden_labels_or_predictions_processed': True
}
(out / 'RULES_SCORE_FEEDBACK_AUDIT.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'report': str(out / 'RULES_SCORE_FEEDBACK_AUDIT.json'), 'sources': sources}, ensure_ascii=False))
