"""Finite-session closeout. No training, uploads, or foreign-process mutations."""
from pathlib import Path
from datetime import datetime,timezone
from collections import defaultdict
import hashlib,json,zipfile,psutil
from controller import save,snapshot
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()

def closeout():
    s=snapshot()
    if not s['closed'] or s['counts']['running'] or s['counts']['queued']:raise ValueError('Active work must drain before closeout')
    if datetime.now(timezone.utc)<datetime.fromisoformat(json.loads((ROOT/'SETTINGS.json').read_text('utf8'))['dispatch_deadline_utc']):raise ValueError('Checkpoint not reached')
    reviewed=set(json.loads((ROOT/'reviewed_jobs.json').read_text('utf8')))
    rows={p.stem:json.loads(p.read_text('utf8')) for p in (ROOT/'results').glob('*.json')}
    if set(rows)-reviewed:raise ValueError('Unreviewed results')
    owned=[]
    for proc in psutil.process_iter(['pid','exe','cmdline','create_time']):
        try:
            args=proc.info.get('cmdline') or []
            if not proc.info.get('exe') or proc.info['exe'].casefold()!=r'D:\python\python.exe'.casefold():continue
            if str(ROOT/'runner.py') in args and 'daemon' in args:owned.append(proc.info['pid'])
            if any(str(ROOT/'snapshots') in a for a in args) and '--job' in args:owned.append(proc.info['pid'])
        except (psutil.Error,TypeError):continue
    if owned:raise ValueError('Exact own training/daemon commands still active')
    excluded=json.loads((ROOT/'EVIDENCE_EXCLUSIONS.json').read_text('utf8'))['excluded_jobs']
    groups=defaultdict(list)
    for v in rows.values():
        if v['job_id'] not in excluded:groups[v['experiment_id']].append(v)
    positives=[]
    for eid,vs in groups.items():
        ds=[v['score_delta_vs_same_local_parent'] for v in sorted(vs,key=lambda z:z['fold'])]
        mean=sum(ds)/len(ds)
        if mean>0:positives.append(dict(experiment_id=eid,deltas=ds,mean=mean,folds=len(ds)))
    positives.sort(key=lambda z:z['mean'],reverse=True)
    ledger=[];compact=[]
    for p in sorted((ROOT/'jobs').glob('*.json')):
        j=json.loads(p.read_text('utf8'));st=json.loads((ROOT/'status'/p.name).read_text('utf8'));v=rows.get(p.stem)
        item=dict(job=j,status=st,result=v,job_record_sha256=sha(p))
        if v:
            item['result_record_sha256']=sha(ROOT/'results'/p.name)
            item['curves_record_sha256']=sha(v['curves_path'])
        ledger.append(item)
        compact.append(dict(job_id=j['job_id'],experiment_id=j['experiment_id'],fold=j['fold'],seed=j['seed'],module=j['module'],
            status=st['status'],source_hash=j['source_hash'],dataset_sha256=j['dataset_sha256'],protocol_sha256=j['protocol_sha256'],
            parent_recipe_hash=j['parent_recipe_hash'],feedback_sha256=j.get('feedback_sha256'),proposal_sha256=j.get('proposal_sha256'),
            actual_code_ancestor_source_hash=j.get('code_ancestor_source_hash'),historical_ancestry_inferred=False,
            algorithm_evidence_excluded=j['job_id'] in excluded,
            metrics=v['metrics'] if v else None,parent_metrics=v['parent_metrics'] if v else None,
            delta=v['score_delta_vs_same_local_parent'] if v else None,seconds=v['seconds'] if v else None,
            finished_at=v['finished_at'] if v else st.get('finished_at'),
            result_record_sha256=item.get('result_record_sha256'),curves_record_sha256=item.get('curves_record_sha256'),
            prediction_sha256=v.get('prediction_sha256') if v else None,model_sha256=v.get('model_sha256') if v else None,
            LOCAL_ONLY=True,official_scores_used=False,reused_development_partition=True))
    for name,values in [('COMPLETE_RESEARCH_LEDGER.jsonl',ledger),('PUBLIC_RESEARCH_LEDGER.jsonl',compact)]:
        (ROOT/name).write_text(''.join(json.dumps(v,ensure_ascii=False,allow_nan=False)+'\n' for v in values),'utf8')
    if (ROOT/'PUBLIC_RESEARCH_LEDGER.jsonl').stat().st_size>2_000_000:raise ValueError('Public ledger unexpectedly large')
    review45=json.loads((ROOT/'REVIEW_45.json').read_text('utf8'))
    verdict=dict(time=now(),session='20261002_until22',checkpoint_beijing='2026-10-02T22:00:00+08:00',
        execution_counts=s['counts'],reviewed_results=len(reviewed),valid_numeric_records=len(rows)-len(excluded),
        excluded_implementation_records=len(excluded),eligible_configuration_mechanism_arms=len(groups),
        these_are_not_independent_worlds_or_unique_architectures=True,
        positive_mean_configuration_arms=positives,
        robust_new_submission_candidates=0,actual_new_submission_zip_paths=[],
        candidate_decision='No new deployment package is recommended. Tiny local positives lack cross-fold or training-order robustness; last two teacher-aligned routes select exact parent. No untrained/test-independent model is relabeled as a candidate.',
        last_batch=dict(experiment='E397',outer_context_deltas=[z['delta'] for z in review45['observed']],
            context_epochs=[z['context_epoch'] for z in review45['observed']],global_control_deltas=[z['global_control_score_delta'] for z in review45['observed']]),
        official_score_archived_only=96.5134,official_best_artifact_association_not_resolved_in_this_session=True,
        no_official_test_prediction_or_score_estimated=True,no_new_training_after_checkpoint=True,
        exact_owned_training_processes_remaining=[],controller_normal_exit=json.loads((ROOT/'SESSION_CLOSED.json').read_text('utf8')),
        full_Dream_RSI_RRSI_implemented=False,controller_audit='RESEARCH_CONTROLLER_AUDIT.json',
        full_local_ledger='COMPLETE_RESEARCH_LEDGER.jsonl',public_compact_ledger='PUBLIC_RESEARCH_LEDGER.jsonl',
        no_raw_labels_predictions_or_weights_in_public_ledger=True,
        supervision_stop='Delete only2-22 after verified publication and local evidence archive')
    save(ROOT/'FINAL_SUMMARY.json',verdict)
    table='\n'.join('| '+v['experiment_id']+' | '+('/'.join(f'{d:+.6f}' for d in v['deltas']))+' | '+f'{v["mean"]:+.6f}'+' |' for v in positives)
    report=f'''# 10月2日22点高炉研究交付报告

本轮结论：**没有得到可推荐的新比赛提交ZIP，没有证据可以宣称达到96.53。** 全部已启动任务已完成，自己的daemon于北京时间22:01:28正常退出，未启动下一夜任务。本轮没有自动上传比赛，没有占用用户的3次提交机会。

## 实际工作量与证据边界

- 完成{len(rows)}个配置×开发折运行；另外{s['counts']['failed']}个运行因LP求解器未返回最优结果而失败，没有生成有效分数。
- 其中16个原始批次42运行发现共享BN的阶段混用错误，保留原始记录，排除其算法效果证据。修复后的12个运行另行冻结并重新评价，仍未超过匹配W07。
- {len(rows)-len(excluded)}个数值记录可进入当前探索汇总，涉及{len(groups)}个配置或机制对照臂。这个数字不是{len(groups)}个完全不同的架构，更不是{len(rows)}个独立世界。
- {len(reviewed)}个完成结果已登记reviewed_jobs。开发折和种子被重复使用，没有未触碰最终留出；已有小增益容易受到选择偏差影响。
- 记录了324项分批工程契约检查；最近7项绑定最后新源码，包括真实教师模型导出、重构推理一致和标签隔离。工程检查不证明预测收益，也不表示在收尾重跑过全部324项。

## 少量正均值记录为什么仍未交新候选

以下均为同划分、同recipe的本地W07差值，**不能与官方96.5134直接比较**。

| 配置 | 各折本地分差 | 均值 |
| --- | --- | --- |
{table}

Warm-SAM最初三折全正，但另一次预先声明的训练顺序确认得到−0.011363/+0.002072/−0.016770，无法称稳定改进。其他正均值臂存在负折、零轮原样父预测或极小单折收益；没有新增合法全量refit、部署复现和独立确认来支持新的提交包。

最后45批是对44批失败机制的进一步探索：保留每个互斥训练教师的确切函数供门控训练及推理使用，避免用全fit教师替换OOF教师。它也改变了门控训练样本分组和三委员会平均，因而不能作为纯粹教师分布变化的单因素实验。已重算每个教师训练数组/划分哈希，并核对保存的39个refit教师状态与实际训练状态。

| 最后实验 | dev0 | dev1 |
| --- | --- | --- |
| 条件门控所选epoch | 0 | 0 |
| 条件门控相对匹配W07分差 | 0 | 0 |
| 单独学习的全局门控相对匹配W07分差 | −0.000267286 | −0.001855702 |

条件门控确实学到了训练关系：dev0元训练MAE从4.639降至4.100秒，内部选择MAE却从4.990升至5.076秒；dev1从4.881降至4.311秒，内部选择从4.711升至4.799秒。内部选择保留epoch0，输出逐位等于父模型；这不是新候选增益。移除该教师替换差异后仍未泛化，说明不能把问题全部归咎于替换差异，也不能据此否定所有专家组合。

## 真正学到的东西与研究方式不足

1. 有些结构有效改善了自己的弱对照，但尚未形成能替代W07的完整预测器。例如全字段存在门学习优于开放MLP约0.286/0.147本地分，仍低于W07约0.377/0.577。跨目标因子和交互协方差也改善加性对照，却仍未超强父版本。不能将弱对照收益当冠军收益。
2. 多条从零训练分支后期过拟合；更深网络、辅助重构、能量下降或状态运动并不保证目标绝对误差降低。需要围绕可泛化的受控机制积累，而非继续增加训练量或拼接名称。
3. 真实联合PC和Attention多次实现并检查过梯度、状态运动及K0/K1/K3，但目前没有稳定强父增益；不能称从未做过，也不能称完整论文复现。
4. 研究控制器不足已核查：当前三种预定义排序策略的历史回放、手工冻结提案和本地executor，没有实现完整Dream的发现树/可执行策略代码演化，亦未装入完整RRSI历史分析、提案、critic、噪声与成本选择、剪枝闭环。此前把整个过程简称Dream-RSI会夸大完成程度。
5. 最后新增了一个真实的前瞻源码父子记录，将代码祖先E396、W07比较父和反馈来源区分开；这是局部改进，不是完整框架已集成。未虚构旧平面任务的谱系。

若未来再授权新研究窗口，应优先把控制器变为可执行的父子/机制档案，给已经优于精确对照的组成部分安排有依据的转移与反例实验，以新线上产出检查调度政策，而非继续扩大固定排序/参数空间。开源AIDE/RRSI/OpenEvolve可借鉴，但集成及效果仍未验证，不能承诺它们自动突破96.53。本轮到此结束，以下建议没有被当作新任务启动。

## 数据与规则核查范围

训练只使用用户确认由官方下载的复赛_train.zip所复制出的2754行训练数据；测试标签未使用。训练归档SHA256：`ff2638023a5aeaba75c98caf6f462c9793f79b2824fece478bc502a295ce585e`；当前训练数组SHA256：`bb67ba7d846f9f0cd8fb3930b02cdab968a2c7f022ff322d5d8fb2a1d9d28841`。测试归档仅留来源记录，SHA256：`fbd32a5f3c0568292821fd2974e10978bf262c73660abaebb6ea86e0f9a32eab`。

每个选择/refit阶段重建自身fit内父预测、预处理及相应训练机制；外层query标签只用于完成后的评价，未传入teacher、refit、memory、epoch选择或校准。官方回执不进入训练、输出校准或研究奖励。没有外部数据/预训练权重、虚构样本时间、逐行修正、RL、收费模型API或云GPU。所有比赛上传由用户操作。

这些是当前源码、哈希及实验协议层面的检查；模型能保存加载复现并不自动等于组委会已认可。官方最高榜单截图96.5134只归档，确切ZIP对应关系在本会话尚未解决，本轮未将其当本地父分，也未重新审定那份历史最高提交件。

## 交付位置及证据

本轮全部新增文件位于`D:/AI+钢铁2/research/20261002_until22/`，未写入或停止其他AI的旧目录、进程、Git索引或HEAD。

- `FINAL_SUMMARY.json`、`FINAL_REPORT.md`：自足结论及实际候选决定。
- `COMPLETE_RESEARCH_LEDGER.jsonl`：本地完整519条任务/状态/结果账本，关联冻结源码、曲线和产物哈希。
- `PUBLIC_RESEARCH_LEDGER.jsonl`：可发布的519条精简聚合账本，无行级标签、预测、训练数据或权重。
- `jobs/`、`status/`、`results/`、`artifacts/`、`snapshots/`、`logs/`：全部真实任务、曲线、模型产物和失败记录保留在本地。
- `REVIEW_44.json`、`REVIEW_45.json`、`DISCOVERY_NODE_45.json`：最后一次有依据的父子探索及来源。
- `EVIDENCE_EXCLUSIONS.json`、`BATCH_42_BN_DEFECT.json`：无效原始效果证据和修复边界。
- `CLOSEOUT_CORRECTIONS.json`：旧“首42全负”的表述修正——E206dev0其实+0.002014，但另外两折−0.004814/−0.072277，不构成稳健候选；317到324的工程计数补记。
- `RESEARCH_CONTROLLER_AUDIT.json`：完整Dream/RRSI尚缺模块及原作者资料核对。
- `STEEL2_RESEARCH_EVIDENCE_20261002.zip`：本地研究记录归档；**不是比赛提交包，没有可上传的result.csv**。归档不收训练原始文件或模型权重，完整产物仍在上述本地目录。
- GitHub分支`codex/steel2-until22-20261002`，目录`research/steel2_until22_20261002/`，只发布源码和精简聚合证据。

原作者资料：Dream [仓库](https://github.com/zhengkid/Dream-RSI)及[论文](https://arxiv.org/html/2609.14858v1)，[RRSI](https://github.com/google-research/rrsi)，[AIDE](https://github.com/WecoAI/aideml)，[OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve)。这里只核对/借鉴研究控制与架构，不曾启动默认的付费模型接口。

交付后删除的自动监督仅为`2-22`。不接管其他监督，不延长到下一夜。
'''
    (ROOT/'FINAL_REPORT.md').write_text(report,'utf8')
    (ROOT/'CURRENT_STATE.md').write_text('本轮已经结束。516完成，3失败，516已审阅；排除16条实现缺陷数值，500条有效探索记录、188个配置/机制臂。没有推荐的新提交ZIP。最后E397两折epoch0精确保留W07，独立全局门控均负。daemon正常退出且无本会话在训进程；22点后没有启动训练。完整结论见FINAL_REPORT.md、FINAL_SUMMARY.json。旧阶段文字保留在SUPERVISOR/历史REVIEW，收尾更正见CLOSEOUT_CORRECTIONS。\n','utf8')
    archive=ROOT/'STEEL2_RESEARCH_EVIDENCE_20261002.zip'
    paths=list(ROOT.glob('*.py'))+list(ROOT.glob('*.md'))+list(ROOT.glob('*.txt'))+list(ROOT.glob('*.json'))+list(ROOT.glob('*.jsonl'))
    for directory in ('jobs','status','results','policy_history'):
        paths.extend((ROOT/directory).glob('*.json'))
    paths.extend((ROOT/'snapshots').rglob('*.py'));paths.extend((ROOT/'logs').glob('*.log'));paths.extend((ROOT/'artifacts').glob('*/curves.json'))
    paths.append(ROOT/'data/warm_experts/source/distribution.py')
    paths=[p for p in sorted(set(paths)) if p.is_file() and p.name not in ('ARCHIVE_INDEX.json','FINAL_PUBLISH_RECEIPT.json')]
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in paths:z.write(p,p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:raise ValueError('Archive CRC error')
        if any(n.lower().endswith(('result.csv','.npz','.pt','.joblib')) for n in z.namelist()):raise ValueError('Unexpected submission/raw data/weights')
    save(ROOT/'ARCHIVE_INDEX.json',dict(time=now(),path=str(archive),sha256=sha(archive),bytes=archive.stat().st_size,files=len(paths),
        is_competition_submission=False,raw_training_data_included=False,weight_files_included=False,
        row_level_prediction_files_included=False,full_local_record_count=len(ledger),public_record_count=len(compact),
        ledger_sha256=sha(ROOT/'COMPLETE_RESEARCH_LEDGER.jsonl'),public_ledger_sha256=sha(ROOT/'PUBLIC_RESEARCH_LEDGER.jsonl')))
    print(json.dumps(dict(closed=True,completed=len(rows),failed=s['counts']['failed'],reviewed=len(reviewed),recommended_new_submission_zips=0,archive_bytes=archive.stat().st_size,archive_sha256=sha(archive))))

if __name__=='__main__':closeout()
