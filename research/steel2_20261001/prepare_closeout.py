"""Preserve local research without representing it as a deployment candidate."""
from pathlib import Path
import json,statistics,zipfile,hashlib
import runner,summarize
ROOT=Path(__file__).resolve().parent
summarize.summarize()
summary=runner.read(ROOT/'LOCAL_SUMMARY.json');snapshot=runner.snapshot()
records=[runner.read(p) for p in sorted((ROOT/'results').glob('*.json'))]
ledger=[]
for r in records:
    ledger.append({k:r.get(k) for k in ('experiment_id','job_id','seed','split','source_hash','recipe_hash','protocol_hash','parent_recipe_hash',
        'metrics','selected_settings','same_weights_step_ablation','compute_cost','local_only','outer_labels_used_for_selection','official_scores_used_for_fitting')})
(ROOT/'RESEARCH_LEDGER.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in ledger),'utf-8')
finalist=next(s for s in summary['summaries'] if s['experiment_id']=='S2_C063_WarmChannelBilinear')
lines=['# 钢铁2研究收尾草稿（待20:00最终停止）','',
    '官方历史最高96.513仅归档，本次没有新的官方成绩或完成全量训练的新提交候选。', '',
    f"已完成{len(summary['summaries'])}种结构配置、{len(records)}组配置×种子×开发fold评估，另有7项教师/表示准备。两项历史确认任务因未能在19:30前启动而取消，不能算作失败模型或完成评估。", '',
    '最后值得保留的方向是：继承当前训练子集实际学到的专家通道函数，冻结原参数，再学习通道之间的低秩双线性交互。它改变了函数内部结构，区别于在原始字段或专家预测差异上再拟合一个残差网络。', '',
    '|C063种子|dev0分差|dev1分差|dev2分差|均值|','|---|---:|---:|---:|---:|']
for seed in (261001,261002):
    rows=sorted((r for r in finalist['rows'] if r['seed']==seed),key=lambda r:r['fold'])
    d=[r['score_delta_same_parent'] for r in rows]
    lines.append('|{}|{:+.6f}|{:+.6f}|{:+.6f}|{:+.6f}|'.format(seed,*d,statistics.mean(d)))
lines.extend(['', '六项比较都对应相同划分、同recipe的真实W07父。合计平均仅+0.000988分，开发集重复使用，没有证明官方成绩会提高。Attention内部耦合平均+0.000182、Attention联合PC平均+0.000159，同样量级很小。', '',
    '此前的主要失败证据是：训练误差下降而内部选择误差上升；PC能量下降和目标移动真实存在，但没有转化为稳定比赛指标收益。改变点估计为类别分布、联合密度或专家函数差异仍未解决这一点。不能据此断言Attention/PC永远无效，也不能继续把加深、加epoch、换seed称为结构探索。', '',
    '本轮计算成本也有问题：把完整嵌套W07确认教师重建放在后段，实际耗时55分58秒；准备到19:30:05才完成，比新训练截止晚约5秒。另有约10分钟因确认seed的历史前缀处理错误而排队。调度已修并有测试，但错过确认窗口是本次安排的实际缺陷。没有以此为理由延长授权时间。', '',
    '已核对确认教师：2065训练行、689历史确认行；各自内部selection/OOF/校准排除查询行。冻结确认任务的输入哈希和warm权重范围也已审计，不过没有执行拟合，所以确认收益仍未知。历史confirmation以前使用过，不是全新未触碰留出。', '',
    'Dream-RSI/RRSI在这里的实际边界：Codex读取反馈，编写不同机制并冻结；程序对已观察前缀做策略变异、回放、排序和停滞约束。有限策略语法及人工源码不等于完整论文系统或任意自主写代码。后续反馈seed保留为独立确认事件，不能把后来结果追溯平均进原探索节点。', '',
    '41项工程测试通过，涵盖查询隔离、真实联合推理梯度、原专家冻结、零输出保留父函数、保存加载和确认事件调度。这些检查不能代替效果验证或赛事方合规认定。未使用官方回执拟合、外部数据/权重、部署全量权重验证、虚构时间、逐行修正、RL、收费API或云GPU。', '',
    '后续若另获授权，优先完成已经冻结的C063历史确认，不能先读取确认标签再改配方；若仍只有微小或不一致收益，转向能改变函数信息来源的结构，而不是放大输出或继续种子扫。确认合同已保留，下一次不必再次花一小时重建。', '',
    '本地交付：完整结果、曲线、冻结源码和缓存留在本研究目录；LOCAL_ONLY证据ZIP不是比赛提交包。原96.513提交件保留原字节，不能将它标成这次新模型。GitHub仅保存源码与精简聚合证据，无原始数据或行级标签/预测。', '',
    '|配置|评估数|实际本地父平均分差|','|---|---:|---:|'])
for s in summary['summaries']:
    lines.append('|{}|{}|{:+.6f}|'.format(s['experiment_id'],len(s['rows']),statistics.mean(r['score_delta_same_parent'] for r in s['rows'])))
(ROOT/'CLOSEOUT_DRAFT.md').write_text('\n'.join(lines)+'\n','utf-8')
release=ROOT.parent.parent/'releases/steel2_20261001';release.mkdir(parents=True,exist_ok=True)
archive=release/'LOCAL_ONLY_Frozen_C063_Evidence_20261001.zip'
files=[ROOT/n for n in ('warm_channel_coupling.py','worker.py','B13_INITIAL_FEEDBACK_REVIEW.json','B14_CONFIRMATION_PREPARATION_REVIEW.json',
    'CONFIRMATION_FREEZE_1900.json','CLOSEOUT_DRAFT.md','TEST_REPORT.json')]
files.append(ROOT/'parent_engine/w07/source/distribution.py')
for seed in (261001,261002):
    artifact=ROOT/'artifacts'/f'S2_C063_WarmChannelBilinear__{seed}'
    files+=list(artifact.glob('*_model.pt'))+list(artifact.glob('*_curves.json'))
manifest={'scope':'LOCAL ONLY research evidence; not submission ZIP, not full-training deployment, not standalone inference kit',
    'files':[{'path':p.relative_to(ROOT).as_posix(),'sha256':runner.sha(p)} for p in files],
    'official_new_score':None,'mean_same_parent_reused_dev_delta':finalist['mean_delta_W07b'],'confirmation_score':None}
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    z.writestr('MANIFEST.json',json.dumps(manifest,ensure_ascii=False,indent=2))
    for p in files:z.write(p,p.relative_to(ROOT).as_posix())
with zipfile.ZipFile(archive) as z:
    for entry in manifest['files']:
        if hashlib.sha256(z.read(entry['path'])).hexdigest()!=entry['sha256']:raise ValueError('Evidence archive hash mismatch')
baseline=ROOT.parent.parent/'baseline_96p513/submitted_96p513.zip'
with zipfile.ZipFile(baseline) as z:
    if z.namelist()!=['result.csv']:raise ValueError('Archived baseline structure differs')
runner.save(release/'DELIVERY_INDEX.json',dict(research_evidence_archive=str(archive),research_archive_sha256=runner.sha(archive),
    not_a_new_submission=True,retained_official_best=96.513,retained_submission_path=str(baseline),retained_submission_sha256=runner.sha(baseline),
    new_submission_path=None,confirmation_score=None,completed_model_fold_evaluations=len(records),completed_teacher_preparation_jobs=7,
    time=runner.now().isoformat(),state=snapshot['counts']))
print(json.dumps(dict(draft=str(ROOT/'CLOSEOUT_DRAFT.md'),evidence_zip=str(archive),new_submission=None,counts=snapshot['counts']),ensure_ascii=False))
