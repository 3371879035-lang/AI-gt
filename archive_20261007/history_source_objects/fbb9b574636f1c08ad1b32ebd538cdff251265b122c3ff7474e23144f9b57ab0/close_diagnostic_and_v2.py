"""Root interpretation and metadata only. Never import a training runtime."""
import hashlib,json,os
from datetime import datetime,timezone
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,z):
    temp=p.with_name(p.name+'.root.partial')
    temp.write_text(json.dumps(z,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    os.replace(temp,p)
def main():
    now=datetime.now(timezone.utc).isoformat()
    ap=ROOT/'orchestration_v2/V2_PROGRESS_AUDIT.json';audit=read(ap)
    done=read(ROOT/'orchestration/deep_v2_run/COMPLETED.json')
    assert done['completed_segments']==20 and audit['passed'] and audit['completed_new_segments_audited']==20
    assert audit['inference_only_optimizer_updates']==0 and not audit['outer_truth_read']
    v2=dict(at=now,root_scientific_review_completed=True,actual_new_segments=20,
        independent_read_only_audit=str(ap),audit_sha256=sha(ap),
        source_curve_events_ID_latest_best_hashes_exact=audit['source_curve_events_ID_latest_best_hashes_exact'],
        complete_actual_families=audit['families'],
        interpretation=[
            'Three raw22 direct branches reached32768. Two retained later own-inner best checkpoints; all selected direct dual metrics remain far below actual same-fold C063 and strong controls.',
            'Time PC dev0 retained its14336 incumbent. Subsequent16384..32768 steps did not establish a new selected best. A small inherited Time improvement is not a new V2 gain.',
            'Latest and selected state differ. Loss bands are conditional on reused development rows, not calibrated independent training variance.',
            'All20 finite segments and four chains completed normally. No restart, new outer evaluation, candidate export or cap extension is authorized by this review.',
            '32768 is a declared finite observation cap, not proof that the whole Transformer class converged or cannot improve.'
        ],optimizer_calls_in_this_review=0,full_training_trajectories_rebuilt=False,
        all_saved_latest_best_forward_and_checkpoint_state_audited=True,
        new_candidate_qualified=False,official_score=None)
    save(ROOT/'orchestration/deep_v2_run/ROOT_CURVE_INTERPRETATION.json',v2)
    save(ROOT/'orchestration/deep_v2_run/reviewed_jobs.json',dict(
        root_scientific_review_completed=True,at=now,actual_segments=20,
        source_audit_sha256=sha(ap),families=[x['family'] for x in audit['families']],
        read_only_forward=True,outer_reward=False,new_candidate_qualified=False))
    dp=ROOT/'mechanism_diagnostic/DIAGNOSTIC.json';diag=read(dp)
    assert diag['scope']['optimizer_calls']==0 and not diag['scope']['outer_truth_read']
    evidence={str(p.relative_to(ROOT)):sha(p) for p in [dp,
        ROOT/'mechanism_diagnostic/DEEP_ENGINEERING.json',
        ROOT/'mechanism_diagnostic/LATENT_ENGINEERING.json',
        ROOT/'mechanism_diagnostic/DIRECT_INTERFACE_CONTRAST.json',
        ROOT/'mechanism_diagnostic/C063_LOSS_DIAGNOSTIC.json',
        ROOT/'baseline_recovery/COMPOSED_RISK_FEASIBILITY.json']}
    review=dict(at=now,status='measured_diagnostic_root_reviewed_new_mechanisms_preparing',
        scope=diag['scope'],evidence_sha256=evidence,
        observed=[
            'At the immutable14336 checkpoints, all nine Time correction outputs have standard deviation1.83e-10..1.36e-6 versus target residual standard deviation.0461...0485.',
            'Sample variation survives numeric embedding but is strongly attenuated through compressed CLS, large common ICL state and final readout. Target gradients remain connected; no unintended detach or risk-unit mismatch was verified.',
            'The auxiliary reconstructs input triples through affine3-to32-to3 modules before labels/attention. Near-zero auxiliary is not evidence of Time learning.',
            'Original support labels encode absolute centered Time while query risk supervises residual Time. This semantic mismatch is an actionable hypothesis, not an established cause.',
            'Original C063 optimizes one expert MAE; only59/1120 of its change enters the final W07 composition. FIT in-sample diagnostic gradient signs differ on5-9percent of rows, without establishing generalization benefit.'
        ],
        next_independent_lines=[dict(directory=str(ROOT/'representation_recovery_v1'),
            state='source_and_engineering_checks_preparing_not_model_training',
            mechanisms='Factor absolute/residual support labels and disabled/enabled zero-output query feature readout, using one actual row-only Time origin.',
            budget='9new stateful chains; original absolute/no-readout controls reused exact; minimum8192, finite32768 with actual checkpoint feedback.',
            main_seed_lr_width_optimizer_unchanged=True),
            dict(directory=str(ROOT/'baseline_recovery/composed_risk_v1'),
            state='strict_inner_teacher_cache_and_head_source_preparing_not_training',
            mechanism='Align final-composition MAE with actual C063warm origin, using strictly row-excluded fully calibrated W07 FIT parent.',
            cache='INNER only351missing distribution members and27canonical bundles; reuse existing117members and9bundles.',
            controls='Actual original C063 risk reused, coefficient-scaled original risk, strict OOF composed risk.',
            not_end_to_end_honesty='Warm own-FIT expert is in-sample; output-offset teacher must be strict row excluded; real query absent all fits.')],
        start_gate='Root review READY/math/isolation/frozen-source gates before either driver starts. Shared WORKER_START.lock serializes count+CPU/RAM+launch+LIVE transaction; total own workers<=14.',
        no_claims=['Optimization cause is not proved','No complete TabPFN/DreamRSI/RRSI replication','No GPU causality claim','No independent noise floor','No new official score or complete ZIP'],
        historical_scored_predictions_not_supervision=True,
        current_models_running=False,source_preparation_running=True)
    save(ROOT/'ROOT_MECHANISM_DIAGNOSTIC_REVIEW.json',review)
    supervisor=ROOT/'SUPERVISOR.txt'
    prefix=(f'最新阶段覆盖（root实核UTC {now}，北京时间约03:30）：V2四方向全部20新段正常完成至32768，12384正常结束绝不重启。全部source/data/checkpoint/optimizer/RNG/曲线事件/ID/best/latest保存前向审计exact，root已读实际checkpoint增益与双目标强控并关闭reviewed_jobs。direct两折较14336刷新自己的弱best，但仍远低actualC063；TimePC best保持14336，后续没有新增best，不出ZIP、不扫参数或延长cap。32768不是整类收敛证明。\n\n'
      'ROOT_MECHANISM_DIAGNOSTIC_REVIEW已绑定6份证据：旧14336的9Time输出近常数，输入重构改善不等Time学习；输入梯度未断开，原因未证。新representation_recovery_v1正在独立准备query读出和绝对/残差support标签的四因子配对，9新stateful链；baseline_recovery/composed_risk_v1正在准备严格INNER-only校准OOF W07缓存（351member+27canonical）与实际C063最终组合风险。两者必须READY/math/隔离/冻结source经root核对才启动，当前不宣称新NN在训。旧C063/跨折/3blind均正常已关闭，不恢复。\n\n'
      '新驱动共享WORKER_START.lock，锁内count实际已记录自己身份、CPU/RAM、launch和LIVE写入；总14单thread、CPU92/free3GiB，未知/AccessDenied身份fail-closed，不能读他人cmdline或停他人进程。当前V2无worker。准备/缓存/训练区分，controller不能无期限等待Codex盯进程。最新publication/APPEND_0255_RECORD已远端双核验b3aa12ec13de9e33ff5a94fd0acbddc31c51a41b，source+aggregate，无行数据/模型/预测。以下历史启动描述不代表当前在训。\n\n')
    supervisor.write_text(prefix+supervisor.read_text(encoding='utf-8-sig'),encoding='utf-8')
    workflow=ROOT/'DELIVERY_WORKFLOW.txt'
    workflow.write_text('Latest root override: V2 all20 complete and root-reviewed. New C063composed cache and representation recovery sources are PREPARING, require root READY review before start. See latest SUPERVISOR and ROOT_MECHANISM_DIAGNOSTIC_REVIEW. Shared WORKER_START.lock; total14, CPU92/free3GiB. Historical commands below are read-only for completed phases.\n\n'+workflow.read_text(encoding='utf-8-sig'),encoding='utf-8')
    print(json.dumps(dict(V2_root_closed=True,new_segments=20,diagnostic_root_closed=True,prepared_lines_not_training=True),ensure_ascii=False))
if __name__=='__main__':main()
