"""Record an independently reviewed finite phase without touching training artifacts."""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone, timedelta

ROOT = Path(__file__).resolve().parent
PHASE = ROOT / 'function_origin_v12'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    now = datetime.now(timezone(timedelta(hours=8))).isoformat()
    review = read(PHASE / 'FEEDBACK_REVIEW.json')
    reviewed = read(PHASE / 'reviewed_jobs.json')
    probe = read(ROOT / 'FINITE_FIT_NEIGHBOR_DIAGNOSTIC.json')
    assert review['all_checks_passed'] and review['completed_unique_jobs'] == 32
    assert review['inner_jobs'] == 18 and review['outer_jobs'] == 14
    assert not review['scientific_promotion'] and not review['official_score_used']
    assert probe['query_or_selection_arrays_not_read'] and probe['model_artifacts_unchanged']
    registry = read(ROOT / 'PHASES_REVIEWED.json')
    entry = dict(phase=str(PHASE), unique_RESULT_count=32, failed=0,
                 feedback_review_sha256=sha(PHASE / 'FEEDBACK_REVIEW.json'),
                 reviewed_jobs_sha256=sha(PHASE / 'reviewed_jobs.json'))
    registry['phases'] = [p for p in registry['phases'] if p['phase'] != str(PHASE)] + [entry]
    total = sum(p['unique_RESULT_count'] for p in registry['phases'])
    assert total == 455
    registry.update(total_actual_unique_jobs=total, total_actual_unique_jobs_reviewed=total)
    write(ROOT / 'PHASES_REVIEWED.json', registry)
    proposal = dict(
        schema='neighborhood_risk_causal_proposal_v1', created=now,
        status='proposed_not_implemented_or_trained', implemented=False,
        queued=False, training_started=False,
        actual_feedback_review=str(PHASE / 'FEEDBACK_REVIEW.json'),
        actual_feedback_sha256=sha(PHASE / 'FEEDBACK_REVIEW.json'),
        FIT_neighborhood_diagnostic=str(ROOT / 'FINITE_FIT_NEIGHBOR_DIAGNOSTIC.json'),
        diagnostic_sha256=sha(ROOT / 'FINITE_FIT_NEIGHBOR_DIAGNOSTIC.json'),
        source_primary=[
            dict(title='Sharpness-Aware Minimization for Efficiently Improving Generalization',
                 url='https://arxiv.org/abs/2010.01412'),
            dict(title='ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning',
                 url='https://proceedings.mlr.press/v139/kwon21b.html')],
        actual_negative_findings=review['paired_comparisons'],
        hypothesis='New hidden states actually learn, but ordinary pointwise FIT risk has not improved matched strong outer parents. Test fixed-neighborhood risk as a different training mechanism; cause and benefit are unproven.',
        finite_arms=[
            'Actual immutable V12 continuation and expansion controls with exact predictions, epochs and full curves',
            'Original topology with fixed-radius SAM',
            'Expanded topology with the same fixed-radius SAM',
            'Ordinary-risk two-pass FIT exposure control for extra computation',
            'Optional ASAM only after checking and testing the primary equation; no radius sweep'],
        required_checks=[
            'Read the primary SAM method before implementing; first FIT gradient, fixed perturbation, second FIT gradient, exact tensor restoration before optimizer update',
            'Restore parameters even on exception; never perturb frozen references, preprocessing or fixed T2 terms',
            'Analytic tiny quadratic verifies perturbation norm, direction and second-point gradient',
            'Unused gradients are excluded; zero perturbation reproduces the specified ordinary-risk control',
            'Same FIT batches, lawful own-FIT capsules, optimizer constants and finite checkpoint opportunities',
            'Own inner selects completed checkpoint; freeze before label-blind outer refit; preserve old Iron',
            'Immutable historical controls and artifact hashes pass before outer truth is read'],
        limitations=[
            'A single FIT-gradient neighbor is not a true maximum neighborhood loss or a proven generalization cause',
            'Parameter radius depends on topology and scaling; raw sharpness is not a topology-independent ranking',
            'Development folds reused, related history worlds, controller noise floor uncalibrated',
            'Two-pass control exposes compute differences; do not claim equal compute without measuring it',
            'No official scores, original689 or query labels used for training, checkpoint choice or policy reward'],
        historical_homology_scope='Narrow search in this workspace research only found no SAM/ASAM implementation; not a claim of global novelty',
        new_submission_created=False)
    write(ROOT / 'NEIGHBORHOOD_RISK_PROPOSAL.json', proposal)
    current = read(ROOT / 'CURRENT_PHASE.json')
    current.update(status='complete_independently_reviewed_not_promoted', updated=now,
                   total_actual_unique_jobs_reviewed=total,
                   completed_review=str(PHASE / 'FEEDBACK_REVIEW.json'),
                   next_independent_origin_proposal=str(ROOT / 'NEIGHBORHOOD_RISK_PROPOSAL.json'),
                   next_cause_proposal=str(ROOT / 'NEIGHBORHOOD_RISK_PROPOSAL.json'),
                   next_origin_real_training_started=False, driver_normal_ended=True,
                   scientific_promotion=False, new_submission_created=False)
    write(ROOT / 'CURRENT_PHASE.json', current)
    old = read(ROOT / 'FUNCTION_PRESERVING_ORIGIN_PROPOSAL.json')
    old.update(status='completed_independently_reviewed_not_promoted', completed=now,
               feedback_review=str(PHASE / 'FEEDBACK_REVIEW.json'),
               feedback_review_sha256=sha(PHASE / 'FEEDBACK_REVIEW.json'),
               scientific_promotion=False)
    write(ROOT / 'FUNCTION_PRESERVING_ORIGIN_PROPOSAL.json', old)
    prompt = '''监督本对话 D:\\AI+钢铁 的10月2日研究至北京时间22:00，每半小时短检查，不循环等待。本监督id=10-1-20。今日3次比赛提交由用户本人处理，不自动上传。只用D:\\python\\python.exe -X utf8 -B。禁止访问或干预D:\\AI+钢铁1、D:\\AI+钢铁2、dream-rsi-2及其他AI进程；只核对自己DRIVER的PID/create/exe/cmdline，不枚举他人cmdline。

先读research/bold_search_20261002/SUPERVISOR.txt、SETTINGS.json、CURRENT_PHASE.json、PHASES_REVIEWED.json及最新proposal/review，以实际文件最新阶段为准。function_origin_v12已正常完成18inner+14unique blind、0fail，driver2824正常结束不重启。32产物的source/data/model/prediction哈希、saved inference、FIT曲线、双目标指标、实际父子和replay已root独立复核；六历史森林inner和实际T2控制匹配。当前455actual unique jobs已完成review，含controls/refits，不是455算法。新增cross-state和hidden block确实学习，但expand对strong父三折-0.002105/-0.010976/0，hidden-0.009393/-0.008007/0；winner继承历史为0，不推广提交，不延续普通风险拓扑的width/seed/epoch微调。

最新NEIGHBORHOOD_RISK_PROPOSAL.json仍只是提案，源码/检查/freeze/训练尚未实现。下一次落实有依据的有限SAM参数邻域风险线：先读primary SAM方法，actual同FIT原拓扑及扩展拓扑起点，配对普通风险两次FIT曝光控制；固定半径不扫参数。第一FIT梯度扰动、第二FIT梯度后用原tensor副本逐位还原再optimizer更新，exception也还原；frozen reference/normalization/T2项不可扰动。先tiny quadratic、unused-grad、rho0、隔离和保存加载等必要检查，再独立freeze并有限排队。9actual FIT-only参数邻域诊断已完成，rho.05固定，所有模型/数据哈希不变；它不是true max、不是泛化退步原因证明，跨拓扑raw半径有尺度限制。ASAM只有primary equation核对后才可选，不强行加入。

所有各fold只用自己的合法same-FIT checkpoint，完整七网络T2 restored公式含upstream/round10 Product与MDV2固定部分，旧Iron逐位保留。V12 FIT父为in-sample own-FIT teacher，明确不是OOF；历史森林使用真实row-excluded FIT OOF及同FIT query teacher。禁止全量部署teacher冒充折内teacher。query/outer truth物理缺席teacher/worker/model/optimizer/refit/inference；owninner只选已完成checkpoint，先冻结graph/config/epoch，再label-blind outer。全部盲产物/source/hash和历史控制gate通过后独立metric process才读outer真值。开发折复用明示；原689不进探索reward，官方96.5134及目标96.53仅用户记录，不进fit/epoch/policy/reward/校准、不与local相减。C063的actual源码/recipe/samefold仍缺，不能用其测试CSV或别的工程冒强控。

Codex亲读新RESULT/FAILED、实际完整或代表曲线、paired strongest本地父子和TREE/POLICY_REPLAY，维护reviewed_jobs及有实测的因果proposal。本地Bayesian用自己同fold实际inner反馈选择有限结构并演化branch顺序，只回放已发生树；grammar exhaustion不是learned stop，相关世界/noise-floor未校准，static/learned terminal相同不宣传策略提升，不声称完整论文或任意源码自研究。有效负结果当轮换实质机制，不扫失败seed/epoch/层数；实现错误修复排除无效证据，不当模型失败。正常完成不恢复，正在训没新结果不是失败；已有合理独立假说和空余资源可并行实现后独立freeze，无新证据短检查结束不等待。

动态CPU/RAM并行：CPU<75%、freeRAM>4.5GB才start，max10且<=physicalcores-4，每worker1thread。不改在训snapshot或停别人任务。只official train及本地自训模型；借鉴TabPFN结构不使用其外部权重。禁external data/pretrained/online inference、test反推标签、匿名ID假时序、逐行修改、RL、收费API、租GPU、自动比赛上传。

两份full_export_v7/builds/magnitude_time4与magnitude_dual12工程完整：新head全2754训练+322无标签推理，两freshprocess CSV/ZIPexact、ZIPonlyresult.csv；旧父为已审计冻结fullteacher，不称本轮重新训练父。OOF teacher1836/queryteacher2754规模差明示，未证明胜C063，不凑5个。后续只有actual inner冻结来源才完整训练/export/verify，源码hash绑定；fixed不读selection，direct不读T2slots。原689若做最后确认，仅对事先固定少量完整候选，不能回灌探索或调mix。

20:30优先冻结确认完整导出，21:00不新开探索，22:00自足交付真实complete ZIP绝对位置、source/recipe/hash/repro和local限制，不足5个直说，不承诺第一。随后仅暂停10-1-20，不动其他任务、不延长次日。按授权隔离Git index，以actual latest remote父快进推codex/bold-search-20261002；保护main HEAD/index及他人脏修改，source/aggregate only，禁公开rows/labels/models/predictions/CSV/ZIP、禁force。remote verified才称发布成功。仅有价值结果、故障、需要操作或22点交付通知，无变化安静结束。'''
    (ROOT / 'SUPERVISOR.txt').write_text(prompt + '\n', encoding='utf-8')
    automation = read(ROOT / 'AUTOMATION_UPDATE.json')
    automation['prompt'] = prompt
    write(ROOT / 'AUTOMATION_UPDATE.json', automation)
    print(json.dumps(dict(phase=current['status'], reviewed_unique_jobs=total,
                         next_proposal=proposal['status'], training_started=False), ensure_ascii=False))


if __name__ == '__main__':
    main()
