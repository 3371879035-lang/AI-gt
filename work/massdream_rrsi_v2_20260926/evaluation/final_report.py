"""Assemble a report from completed evidence, without training or selection."""
import sys,json
from pathlib import Path
from collections import Counter
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE))
from run import read,write,sha,REPO

def make():
    out=HERE/'runs/cpu_v2_01'
    nodes=read(out/'REAL_HISTORY.json')
    done=[n for n in nodes if n['status']=='completed']
    confirm=read(out/'CONFIRMATION.json')
    pilot=read(out/'controller_pilot_v21/SUMMARY.json')
    verification=read(out/'VERIFICATION.json')
    generalization=read(HERE/'GENERALIZATION.json')
    stats=[read(p) for p in sorted(out.glob('round_*/DREAM_STATS.json'))]
    best=max(done,key=lambda n:n['outcome']['delta_score'])
    rounds=[]
    for r in range(len(stats)):
        group=[n for n in done if n['round_index']==r]
        rounds.append({'round':r,'jobs':len(group),'best_delta_score':max(n['outcome']['delta_score'] for n in group),
                       'family_counts':dict(Counter(n['recipe']['family'] for n in group)),
                       'exact_agent_founders':sum(n.get('faithful_agent_founder',False) for n in group),
                       'worker_seconds':sum(n['cost'] for n in group),
                       'max_job_seconds':max(n['cost'] for n in group)})
    report={'stage':'implemented_and_executed_cpu_v2_1','official_best_unchanged':96.4786,
        'new_official_score':None,'main_research_jobs':len(done),'main_candidate_folds':sum(len(n['folds']) for n in done),
        'control_new_candidate_folds':pilot['round_robin']['new_candidate_fold_evaluations'],
        'confirmation_candidate_folds':sum(len(n['folds']) for n in confirm),
        'dream_program_evaluations':sum(x['policies'] for x in stats),
        'llm_proposal_batches':len(stats),'llm_calls_not_equal_dream_program_count':True,
        'rounds':rounds,'best_development_node':best['id'],'best_development_delta':best['outcome'],
        'confirmation':[{'id':n['id'],'status':n['status'],'outcome':n.get('outcome')} for n in confirm],
        'fresh_fits_not_checkpoint_continuations':True,'verification_passed':verification['passed'],
        'test_count':54,'current_champion_sha256':sha(REPO/'CURRENT_BEST.json'),
        'additional_generalization_diagnostic_fits':2,
        'generalization_deeper_minus_root':generalization['observed_deeper_minus_root'],
        'limitations':['Bounded six-family typed programs; no arbitrary code self-modification.',
            'CLI requires new agent proposal artifacts; this conversation supplies them through actual Codex agents.',
            'Old partial histories are diagnostic only, not invented replay trees.',
            'Historical selection has used all training rows before; confirmation is not a never-seen historical holdout.',
            'First-batch controller pilot does not establish recursive-search superiority.',
            'No official submission or promotion was made.']}
    write(HERE/'STATUS.json',report)
    text=['# 下一代 CPU 研究闭环：实际运行结果','',
          '**已经实现并执行三轮研究闭环，完成一次根据实际失败修改搜索器的迭代。本轮没有新的官方成绩，V20Y 96.4786 保持不变。**','',
          '## 历史瓶颈与本轮发现','',
          '历史证据支持 Time 长期停滞、近期主要沿已有 Iron 方向微调，以及旧策略主要改变预定任务顺序；这些不证明缺少某框架就是唯一原因。V20X 与 V20Y 的逐目标差异支持独立保存专家。详见 HISTORY_DIAGNOSIS.md。','',
          '本轮第二次真实调度出现 5/6 任务集中到 local_ridge，原因是“未尝试模型族”在排序中压过其他依据。已保留原代码和结果，并在 v2.1 加入全局同族最多两个名额、至少两个精确代理提案名额、未来必需岛的可行性检查、实际父节点与容量暂缓记录。','',
          '## 实际工作量','',
          f'- 3 批真实研究代理提案；每批 4096 个有效程序变体，共 {report["dream_program_evaluations"]} 次历史回放评估。第一批没有可因果回放的旧节点，不虚称其回放提供了预测能力。',
          f'- 主研究 {len(done)} 个配方 × 3 折 = {report["main_candidate_folds"]} 个候选折；轮转对照另有 {report["control_new_candidate_folds"]} 个候选折；确认另有 {report["confirmation_candidate_folds"]} 个。',
          '- 局部回归按查询点拟合，教师也有内部拟合；不把底层上万次小求解宣传成上万个独立模型。',
          '- 固定控制器与第一批主研究相同，复用已校验结果，不重复计为新训练。',
          '- 后代均从头拟合，不是 checkpoint 接续。最多三个活跃训练进程；未租 GPU。','',
          '## 开发结果','',
          '| 轮次 | 完成配方 | 最好综合分差（相对同折 V20Y） | 实际家族分布 |','|---|---:|---:|---|']
    for r in rounds:
        text.append(f'| {r["round"]+1} | {r["jobs"]} | {r["best_delta_score"]:+.6f} | {r["family_counts"]} |')
    text+=['','## 为什么不是只扩大参数','',
           '另外按相同 dev0 行和随机种子重新拟合两种 attention 配方，验证预测与原归档在浮点容差内一致；额外2次诊断拟合，不计为新候选。','',
           '| 模型 | 训练分 | 验证原始分 |','|---|---:|---:|',
           f'| V20Y | {generalization["baseline"]["train"]["score"]:.4f} | {generalization["baseline"]["valid"]["score"]:.4f} |']
    for g in generalization['records']:
        text.append(f'| {g["learner"]["trainable_parameters"]}参数 / {g["recipe"]["epochs"]}轮 attention | {g["train"]["score"]:.4f} | {g["valid_raw"]["score"]:.4f} |')
    text+=['','加深配方训练分上升而验证分下降，暴露这两个配方的泛化退化。层数、训练轮数和权重衰减同时变化，因此不能归因于参数量一个因素，也不能据此宣称数据上限或所有大网络无效。']
    text+=['','原始独立预测与混合后预测同时保存。缩小混合权重导致的较小负差不解释成新模型更强。','',
           '## 冻结方案后的确认','',
           '| 节点 | 综合分差 | Iron 分量 | Time 分量 |','|---|---:|---:|---:|']
    for n in confirm:
        d=n.get('outcome',{})
        text.append(f'| {n["id"]} | {d.get("delta_score",float("nan")):+.6f} | {d.get("delta_iron",float("nan")):+.6f} | {d.get("delta_time",float("nan")):+.6f} |')
    text+=['','确认前排除目标列完全复制冠军的零差候选，避免把“没有修改 Iron”误当作 Iron 专家；候选选择说明保存在冻结文件旁。确认不反馈给这三轮生成器。','',
           '## 验证与交付','',
           '- 54 项测试通过；实际保存的全部开发预测重算、旧代码种群重建和回放抽查通过。V20Y 原有15项测试另行通过。',
           '- 原始源码版本、每轮提案、4096种群、真实预测、时间/成本、父子与源文件指纹均保留；当前官方指针未改变。',
           '- 数值学习器与原冠军源码在控制器修正前后逐字节相同，首批对照复用检查另有独立记录。',
           '- 运行说明见 README.md；代理记录见 AGENT_RESEARCH_LOG.md；控制修正见 evaluation/CRITIC_PATCH_V2_1.md。','',
           '## 结论边界','',
           '这次交付的是能实际提出、回放、训练、吸收反馈并修正分配行为的下一代半开放研究系统，不是新的高分模型。当前六类适配器之外的任意代码生成、无人值守LLM API、多阶段等计算预算控制器优越性实验尚未实现。进一步神经研究应使用泛化诊断决定目标、正则与训练方式；不能从训练集拟合更好就推断单纯放大网络会涨分。']
    (HERE/'REPORT.md').write_text('\n'.join(text)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':make()
