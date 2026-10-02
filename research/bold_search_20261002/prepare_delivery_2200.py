"""Prepare verified existing submission files; no training or competition upload."""
from datetime import datetime
from pathlib import Path
import csv
import io
import shutil
import zipfile
from common import ROOT, read, write, sha

state=read(ROOT/'CURRENT_PHASE.json')
assert state['root_current_phase_review_complete'] and state['audit_completed']
export=ROOT/'full_export_v7'
delivery=ROOT/'delivery_2200'
delivery.mkdir(exist_ok=True)
entries=[]
for name in ('magnitude_time4','magnitude_dual12'):
    build=export/'builds'/name
    ready=read(build/'READY_SUBMISSION.json')
    source=Path(ready['zip_path'])
    assert sha(source)==ready['zip_sha256']
    assert ready['full_fixed_fit_complete'] and ready['fresh_process_csv_exact'] and ready['fresh_process_zip_exact']
    with zipfile.ZipFile(source) as z:
        assert z.namelist()==['result.csv']
        raw=z.read('result.csv')
        import hashlib
        assert hashlib.sha256(raw).hexdigest()==ready['result_sha256']
        rows=list(csv.reader(io.StringIO(raw.decode('utf-8-sig'))))
        assert len(rows)==323
    folder=delivery/name
    folder.mkdir(exist_ok=True)
    dest=folder/source.name
    if dest.exists():
        assert sha(dest)==ready['zip_sha256'], 'Do not overwrite a different existing delivery'
    else:
        shutil.copy2(source,dest)
    assert sha(dest)==ready['zip_sha256']
    entries.append(dict(candidate=name,classification='ENGINEERING_COMPLETE_UNPROVEN_RISK_CANDIDATE',
        zip_path=str(dest),original_verified_zip_path=str(source),zip_sha256=ready['zip_sha256'],
        result_sha256=ready['result_sha256'],source_job=ready['source_job'],fixed_steps=ready['fixed_steps'],
        fit_rows=2754,test_rows=322,source_and_model_build=str(build),
        exporter_source_sha256=sha(export/'export.py'),recipe_sha256=sha(build/'recipe.json'),
        fresh_process_csv_zip_exact=True,new_training_scope=ready['new_fit_scope'],
        official_score=None,demonstrated_better_than_C063=False,
        reproduce_in_this_workspace=[str(Path('D:/python/python.exe')),'-X','utf8','-B',str(export/'export.py'),'infer','--build',str(build)],
        support_size_limitation='Training OOF teachers use1836 rows; deployment query teachers use2754. Historical full T2 parents are audited frozen artifacts, not freshly retrained in this export.'))
registry=read(ROOT/'PHASES_REVIEWED.json')
report=dict(status='PREPARED_FOR_2200_ACCEPTANCE_NOT_NEW_RESEARCH_GAIN',
    prepared_at=datetime.now().astimezone().isoformat(),workspace=str(ROOT),
    completed_root_reviewed_actual_unique_jobs=registry['total_actual_unique_jobs_reviewed'],
    counts_include_controls_and_refits_not_independent_algorithms=True,
    current_phase=dict(name='correction_risk_origin_v44',inner=39,unique_blind=35,failures=0,
        independently_audited=True,nine_prospective_inner_complete_FIT_replays=True,
        not_all_outer_NN_trajectories_rebuilt=True,
        root_review_path=str(ROOT/'correction_risk_origin_v44'/'ROOT_CURVE_INTERPRETATION.json')),
    qualified_new_improvements=0,complete_new_risk_candidates=len(entries),
    five_qualified_candidates_available=False,candidates=entries,
    historical_official_best=dict(name='C063 Bilinear',user_reported_score=96.5134,
        path='C:/Users/huani/Desktop/Steel_Final5_20261001_2325/01_Codex1_C063_Bilinear/求放过_bf_tap_predict_round2.zip',
        evidence='User-provided submission receipt; not reproduced as a same-fold C063 control in this study.',
        reaudited_here=False,official_score_used_for_training=False),
    failed_current_winner_vs_matched_local_strong=[-.008625677070440929,-.02948111887398852,0],
    limitations=['Repeated development folds; original689 remains outside exploration reward.',
        'No complete C063 source/recipe/matched-fold reconstruction integrated.',
        'No calibrated evaluator noise floor and no demonstrated learned-search policy gain.',
        'Dream-RSI/RRSI implementation is a bounded inspiration, not full paper reproduction.',
        'V32 cold-model learning curves were still rising at320updates; those negatives cannot establish a family-level plateau.',
        'No measured CPU/GPU speed comparison; no claim that GPU alone reaches96.5361.'],
    process_diagnostics=[str(ROOT/'TRAINING_BUDGET_DIAGNOSTIC_2100.json'),str(ROOT/'RSI_ORCHESTRATION_CORRECTION_PROPOSAL.json')],
    reproduction_scope='Existing verified new-head full training and frozen-parent inference pipeline in this workspace; not a new clean-room re-training of all historical T2 parent weights.',
    competition_uploaded=False,new_training_started=False,other_AI_tasks_unchanged=True)
write(ROOT/'DELIVERY_2200_MANIFEST.json',report)
prefix=('最新收尾覆盖：V44的39inner+35uniqueblind已正常完成，独立audit33912正常完成74artifact与9训练前固定inner全轨迹，'
    'root已亲读全部指标/9完整曲线/实际ordinary及strong配对/三replay并关闭reviewed_jobs，registry总2619actualuniquejobs含controls/refits，不是2619算法。'
    '原driver41596和audit33912均正常结束，绝不恢复；目前本任务无worker/queue，只有22点验收待完成。'
    'winnerstrong[-.008625677070,-.029481118874,0]仍负，无合格新改进。DELIVERY_2200_MANIFEST.json已备好两份完整风险候选ZIP及hash/recipe/repro路径，'
    '实际校验ZIP只result.csv、322行且CSV/ZIPsha匹配既有freshprocess回执，未新训练。两份未证明胜C063，不能凑五个合格候选。'
    'TRAINING_BUDGET_DIAGNOSTIC_2100记录V32全部15冷模型320step末区间FIT/inner仍涨，既有负metric有效但不能判整类已训充分。'
    'RSI_ORCHESTRATION_CORRECTION_PROPOSAL记录Dream官方fullcode尚在准备、RRSI已有代码；当前replay不作policyreward、feedback固定2轮、noise未校准，'
    '仅方法差距审计/设计，未实现新pipeline，禁止把提案说上线。原689/outer/official仍不进reward。'
    '已过21点不新探索，22点自足交付后仅暂停10-1-20，不动其他任务、不自动次日延长。\n\n')
supervisor=ROOT/'SUPERVISOR.txt'
old=supervisor.read_text(encoding='utf-8')
marker='监督本对话 D:\\AI+钢铁 的10月2日研究'
index=old.rfind(marker)
assert index>=0
text=prefix+old[index:]
supervisor.write_text(text,encoding='utf-8')
automation=read(ROOT/'AUTOMATION_UPDATE.json')
automation['prompt']=text
write(ROOT/'AUTOMATION_UPDATE.json',automation)
print(dict(complete_risk_candidates=2,qualified_new_improvements=0,delivery=str(delivery),root_reviewed=2619))
