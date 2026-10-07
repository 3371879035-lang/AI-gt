"""Read-only audit of learned artefacts, then save the interrupted-session closeout.

This module never fits a model, starts a worker, or creates a competition result.
Research records remain local; only source and aggregate evidence are published.
"""
from datetime import datetime,timezone,timedelta
import ast
import hashlib
import json
from pathlib import Path
import psutil
from runner import ROOT,read,save,now


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def closeout():
    closed=read(ROOT/'CLOSED.json');settings=read(ROOT/'SETTINGS.json')
    if not closed or now()<datetime.fromisoformat(settings['stop_at']):raise ValueError('This is a deadline closeout only')
    owned=[]
    for process in psutil.process_iter(['pid','exe','cmdline','create_time']):
        try:
            cmd=process.info['cmdline'] or []
            if str(process.info['exe']).lower()!=r'D:\python\python.exe'.lower():continue
            if str(ROOT/'runner.py') in cmd or ('--job' in cmd and str(ROOT/'jobs') in ' '.join(cmd)):
                owned.append(process.info)
        except psutil.Error:pass
    if owned:raise RuntimeError('A session-owned training process is still live')
    events=[json.loads(line) for line in (ROOT/'events.jsonl').read_text('utf-8').splitlines()]
    jobs=[read(p) for p in sorted((ROOT/'jobs').glob('*.json'))]
    statuses={j['job_id']:read(ROOT/'status'/f"{j['job_id']}.json") for j in jobs}
    rows=[read(p) for p in sorted((ROOT/'results').glob('*.json'))]
    summary=read(ROOT/'LOCAL_SUMMARY.json');review=read(ROOT/'C005_STRUCTURES_REVIEW.json')
    files={}
    def record(path):
        p=Path(path).resolve()
        if not p.is_relative_to(ROOT.resolve()):raise ValueError('Audit path escapes this session')
        files[p.relative_to(ROOT).as_posix()]={'sha256':digest(p),'bytes':p.stat().st_size}
        return files[p.relative_to(ROOT).as_posix()]['sha256']
    for j in jobs:
        if statuses[j['job_id']]['status']!='completed':raise ValueError('Unexpected incomplete job')
        record(ROOT/'jobs'/f"{j['job_id']}.json")
        record(ROOT/'status'/f"{j['job_id']}.json")
        record(ROOT/'artifacts'/j['job_id']/'DONE.json')
        for name,h in j['source_files'].items():
            if record(Path(j['source_dir'])/name)!=h:raise ValueError('Frozen source hash mismatch')
        if record(ROOT/'data/dataset.npz')!=j['dataset_hash'] or record(ROOT/'data/protocol.json')!=j['protocol_hash']:
            raise ValueError('Dataset/protocol hash mismatch')
        if j.get('kind')=='baseline':
            record(ROOT/'artifacts'/j['job_id']/'PARENT_METADATA.json')
        for fold in j.get('folds',[]):
            if record(fold['parent_path'])!=fold['parent_hash'] or record(fold['metadata_path'])!=fold['metadata_hash']:
                raise ValueError('Canonical parent provenance hash mismatch')
    for r in rows:
        if not r['protocol_valid'] or r['outer_labels_used_for_selection'] or r['official_scores_used_for_fitting']:
            raise ValueError('Invalid result provenance flags')
        record(ROOT/'results'/f"{r['job_id']}__{r['split']}.json")
        record(r['curves_path']);record(r['model_path'])
        if record(r['predictions_path'])!=r['prediction_hash']:raise ValueError('Prediction artefact hash mismatch')
    for r in review['rows']:
        path=ROOT/'results'/f"{r['id']}__261001__{r['fold']}.json"
        if digest(path)!=r['record_sha256'] or digest(read(path)['curves_path'])!=r['curve_sha256']:
            raise ValueError('Feedback no longer matches its recorded evidence')
    syntax=[]
    for p in list(ROOT.glob('*.py'))+list((ROOT/'tests').glob('*.py')):
        ast.parse(p.read_text('utf-8'),filename=str(p));syntax.append(p.name)
    proposal=read(ROOT/'proposals/C006_frozen_physical.json')
    next_ids=[e['experiment_id'] for e in proposal['experiments']]
    if any(j.get('experiment_id') in next_ids for j in jobs):raise ValueError('Pending proposal unexpectedly trained')
    proposal.update(status='PREPARED_NOT_QUEUED_AFTER_INTERRUPTION',
        closed_session_training_authorized=False,scientific_results=None,
        notice='Source and tests were prepared before interruption. This proposal was saved during closeout, and has no jobs, learned checkpoints or scientific results.')
    save(ROOT/'proposals/C006_frozen_physical.json',proposal)
    finished=[e for e in events if e['event']=='job_finished']
    last_finished=max(finished,key=lambda e:e['time'])
    best=max(summary['summaries'],key=lambda r:r['mean_delta_T2'])
    manifest={'created_at':now().isoformat(),'scope':'Full local learned artefact provenance; hashes only, no row values',
        'files':files,'frozen_sources_predictions_models_and_parent_hashes_verified':True,
        'hashes_do_not_certify_official_data_version_or_algorithm_legality':True}
    save(ROOT/'SOURCE_AND_EVIDENCE_MANIFEST.json',manifest)
    audit={'created_at':now().isoformat(),'status':'CLOSED_AT_AUTHORIZED_DEADLINE_WITH_SUPERVISION_INTERRUPTION',
        'closed_at_utc':closed['time'],'closed_at_beijing':datetime.fromisoformat(closed['time']).astimezone(timezone(timedelta(hours=8))).isoformat(),
        'user_reported_overnight_network_outage':True,'network_outage_exact_time_verified':False,
        'last_job_finished_utc':last_finished['time'],
        'last_job_finished_beijing':datetime.fromisoformat(last_finished['time']).astimezone(timezone(timedelta(hours=8))).isoformat(),
        'completed_jobs':len(jobs),'model_configurations':len(summary['summaries']),
        'model_fold_evaluations':len(rows),'W07_baseline_rebuild_jobs':sum(j.get('kind')=='baseline' for j in jobs),
        'live_owned_training_processes':owned,'new_training_launched_after_deadline':False,
        'failed_jobs':sum(s['status']=='failed' for s in statuses.values()),
        'current_source_syntax_checked':len(syntax),
        'pending_C006_experiments':next_ids,'pending_C006_status':'implemented_and_previously_tested_not_queued_not_trained',
        'previous_engineering_test_evidence':'Prior Codex tool outputs: full unittest discovery 67 passed; after the final refit-boundary validation change, 4 targeted freezing tests passed. Not rerun after the training deadline.',
        'best_local_configuration':best['experiment_id'],'best_mean_delta_T2':best['mean_delta_T2'],
        'best_mean_delta_W07b':best['mean_delta_W07b'],
        'no_reliable_new_submission_candidate':True,'new_competition_result_zip_created':False,
        'official_best_archived_only':96.513,'official_scores_used_for_fitting':False,
        'candidate_confirmation_after_09_00_not_performed_due_to_interrupted_supervision':True,
        'reused_development_partitions_not_independent_holdout':True,
        'official_data_version_source_documentation':'pending; checksum reproduction alone is not compliance approval',
        'automation_id':'dream-rsi-2','automation_status':'PAUSED',
        'policy_status':read(ROOT/'exploration_feedback.json')['deployment_status'],
        'full_manifest_sha256':digest(ROOT/'SOURCE_AND_EVIDENCE_MANIFEST.json')}
    save(ROOT/'FINAL_STATE_20261001.json',audit)
    table=[]
    for r in summary['summaries']:
        table.append(f"| {r['experiment_id']} | {r['mean_delta_T2']:+.6f} | {r['mean_delta_W07b']:+.6f} |")
    report=f"""# 10月1日研究收尾：监督中断，结果已保全

本会话已结束。实际完成24个模型配方、72组配方×开发折评估，以及3个W07b折内基准重建任务，共27个执行任务；0失败。控制配方不算独立机制，三个开发折均为历史复用分区。

## 断网与实际运行

用户报告半夜断网，本地日志不能独立定位断网时刻。最后一批7个实验于北京时间 {audit['last_job_finished_beijing']} 全部完成，此后没有新任务入队。Codex在约02:12审阅结果、约02:15保存下一步代码，后续监督中断。执行器在 {audit['closed_at_beijing']} 按既定截止自动退出。并非通宵持续迭代，也没有正在运行的本会话训练。不能将空闲时段算成研究成果。

C006的4个冻结参数边界配置只有代码和此前工程测试，没有入队、训练或验证结果。收尾时保存其提案并明确标记 PREPARED_NOT_QUEUED_AFTER_INTERRUPTION；不把它们记作失败或候选。09:00额外种子确认没有进行。

## 学到了什么

教师能量偏导监督使独立PC分支相对本地C002改善0.405521分，但仍比匹配T2低0.627363分。完整输入共享路径、组可靠性能量和Attention结合后，C020相对其本地C013前版本三折全部改善，平均+0.318654分；仍比同折T2低0.446033分。这是分支内部的进步，不能替代冠军。

C020的物理标签全参数微调在两折选择0轮、另一折选择5轮，而晚期训练误差继续降低，内部选择误差上升。下一步假说是冻结已经学到的能量/输入函数，仅调整初始读出，或进一步调整能量的目标位置头。该假说尚未实测，不断言它一定解决过拟合。

二阶正分母有理函数及匹配多项式控制未形成收益：独立起点在训练和外层验证上都偏弱，父残差路线多数回退0轮。退出这些原配方，不能靠加seed或轮数把负证据包装成新探索。

条件密度父残差配置的平均T2增益仅+0.000249分且比匹配W07b低0.007274分，并非可靠新候选。本轮没有新比赛ZIP，官方最高96.513仅归档，没有用来训练、选epoch、奖励策略或校准输出。

## Dream-RSI/RRSI的实际范围

Codex读取已完成曲线和反馈后设计下一批结构/监督机制，执行器只运行冻结提案。探索policy在可见历史前缀上做有限mutation和回放；现有反馈保留原policy，策略优势证据不足。只有一棵有限历史树，没有多个独立历史世界的验证，不能称完整论文实现，也不能称断网后训练模型仍自主编写下一代代码。

## 本地匹配比较

均为三个复用开发折的平均分差；T2为真七网络折内父，W07b为当前训练子集内重建19唯一成员和OOF校准的父版本。所有记录仅本地，不与官方绝对成绩混用。

| 配方 | 对匹配T2分差 | 对匹配W07b分差 |
|---|---:|---:|
"""+'\n'.join(table)+f"""

## 保存与边界

全部冻结源码、父版本元数据、权重、预测、曲线、job日志和结果保存在本目录。SOURCE_AND_EVIDENCE_MANIFEST.json校验了 {len(files)} 个源/结果/模型/预测/父记录文件的SHA；文件一致性不能自动证明官方数据版本或算法合规，数据来源版本凭证仍待完善。原始数据、行级标签与模型权重不在本次新增GitHub提交中。

只发布本任务源码与聚合证据到 codex/overnight-20261001，使用独立Git index，保护主工作区其他修改。半小时自动监督 dream-rsi-2 已暂停。本会话不再启动训练或自动提交比赛。
"""
    (ROOT/'FINAL_REPORT_20261001.md').write_text(report,'utf-8')
    state=read(ROOT/'SUPERVISOR_STATE.json');state.update(session_status=audit['status'],
        closed_at=closed['time'],next_proposal='C006_frozen_physical.json (not queued)',
        final_report=str(ROOT/'FINAL_REPORT_20261001.md'));save(ROOT/'SUPERVISOR_STATE.json',state)
    print(json.dumps({'jobs':len(jobs),'configurations':len(summary['summaries']),'evaluations':len(rows),
        'verified_files':len(files),'new_candidate':False,'pending_four_not_trained':True,
        'report':str(ROOT/'FINAL_REPORT_20261001.md')},ensure_ascii=False))


if __name__=='__main__':closeout()
