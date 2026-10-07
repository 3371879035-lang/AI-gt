"""Root terminal interpretation. Read completed evidence; never optimize a model."""
from pathlib import Path
import hashlib,json,os
from datetime import datetime,timezone
import psutil

ROOT=Path(__file__).resolve().parent
PHASE=ROOT/'context_association_risk_v1'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,obj):
    tmp=p.with_suffix(p.suffix+'.root.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.replace(tmp,p)

def main():
    receipt=PHASE/'readonly_review/FINAL_AUDIT_20261002T213545Z.json'
    a=read(receipt)
    assert a['passed'] and a['total_completed_artifacts']==54
    assert a['checkpoint_model_AdamW_RNG_checks']==54
    assert a['optimizer_updates']==0 and not a['full_training_optimization_trajectory_rebuilt']
    assert sha(PHASE/'SESSION.json')==a['SESSION_sha256']
    assert sha(PHASE/'COMPLETED.json')==a['COMPLETED_sha256']
    for name,h in a['sources'].items():assert sha(PHASE/'snapshot'/name)==h
    ident=read(PHASE/'DRIVER.json')
    try:
        proc=psutil.Process(ident['pid'])
        matching=abs(proc.create_time()-ident['created'])<.001
        if matching:
            assert proc.exe().casefold()==ident['exe'].casefold()
            assert proc.cmdline()==ident['cmdline']
            raise RuntimeError('Own driver still alive; terminal closure blocked')
    except psutil.NoSuchProcess:pass
    live=read(PHASE/'LIVE.json');assert not live['running'] and live['ready']==0
    old=read(PHASE/'reviewed_jobs.json')
    evidence=[receipt,PHASE/'readonly_review/AUDIT_NUMERIC_REPAIR_20261003.json',
              PHASE/'diagnostics/LABEL_PATH_DIAGNOSTIC.json',
              PHASE/'diagnostics/LABEL_PATH_INTERPRETATION.json',
              PHASE/'diagnostics/LABEL_PATH_SOURCE_REVIEW.json',
              ROOT/'mechanism_diagnostic/SCALAR_LABEL_PATH_HOMOLOGY.json',
              ROOT/'mechanism_diagnostic/RANK_N_CONTRAST_LITERAL_LABEL_PROPOSAL.json']
    folds={}
    for f,v in a['folds'].items():
        assert len(v['curve_summary'])==18
        assert len(v['all_checkpoint_state_provenance'])==18
        folds[f]={k:v[k] for k in ('best_steps','best_score','best_delta_strong',
            'best_conditional_paired_band','latest_steps','latest_score','latest_delta_strong',
            'latest_conditional_paired_band','association_motion')}
        folds[f]['root_read_all_18_compact_checkpoints']=True
    result=dict(schema='root_association_terminal_review_v1',
        status='FINITE_COMPLETED_ROOT_REVIEWED_NO_PROMOTION',
        root_scientific_review_completed=True,captured_UTC=datetime.now(timezone.utc).isoformat(),
        actual_new_chains=3,actual_historical_ordinary_chains_reused=3,
        completed_checkpoint_points_reviewed=54,new_points_since_previous_cut=21,
        complete_chains=3,actual_steps_each=32768,actual_FIT_episodes=98304,
        checkpoint_count_is_not_model_count=True,driver_identity=ident,driver_alive=False,
        source_bindings_verified=11,source_hashes=a['sources'],
        previous_partial_review_sha256=sha(PHASE/'reviewed_jobs.json'),
        previous_partial_status=old['status'],
        evidence=[dict(path=str(p),sha256=sha(p)) for p in evidence],folds=folds,
        best_conditional_paired_CIs_all_include_zero=all(v['best_conditional_paired_band']['lower']<0<v['best_conditional_paired_band']['upper'] for v in folds.values()),
        root_read_scope='All three full compact FIT/inner curves, stored paired actual same-step controls, terminal decisions, independent readonly receipt and twelve FIT-only label-path panels',
        diagnosis=[
            'At externally selected checkpoints sample-specific support labels have nearly zero influence; an almost constant correction can produce tiny conditional development gains.',
            'dev0 develops nonconstant context response late, while FIT improves and own-inner deteriorates. Therefore not all three endpoints are inactive.',
            'dev1 large late delta over ordinary reflects actual ordinary deterioration, not demonstrated support-association or strong-parent gain.',
            'Label embeddings and gradients exist; no evidence proves LayerNorm alone caused the collapse, or that the whole Transformer family failed.',
            'All three terminate at a predeclared finite cap. This does not establish convergence, training sufficiency or an irreducible noise floor.'
        ],
        independent_audit_scope=dict(all_artifacts_and_state=54,adjacent_resume_links=51,
            saved_feature_only_forwards=6,optimizer_created=False,optimizer_updates=0,
            full_optimization_trajectory_rebuilt=False,new_metric_recomputation=False),
        audit_numeric_repair='Original float64 scalar tolerance falsely failed near loss2.44; original float32 operation-order replay is exact. Failed receipt retained; no risk/source/optimizer change.',
        controls='45 actual ordinary same-step points only; unavailable later ordinary predictions/scores remain unknown',
        scientific_limits=['Development folds repeatedly reused','Conditional row intervals are not independent training variance','Margin has two forwards versus ordinary one; not equal actual FLOPs','No outer/official/original689 reward'],
        candidate_qualified=False,new_official_score=None,full_export_authorized=False,
        new_training_or_restart_performed_by_review=False,
        next_action='Independently implement and test RNC-inspired FIT target-distance geometry plus literal label-value output. Existing literal kernel primitive is control; no claim it is new. No freeze or launch yet.')
    write(PHASE/'ROOT_TERMINAL_REVIEW.json',result)
    result['root_terminal_review_sha256']=sha(PHASE/'ROOT_TERMINAL_REVIEW.json')
    write(PHASE/'reviewed_jobs.json',result)
    now=result['captured_UTC']
    prefix=(f'最新root闭环（UTC {now}）：context_association_risk_v1三条真实stateful链各32768正常有限完成，54checkpoint/98304FIT episode，0trainingfail；18628正常dead不恢复。全部11source、54artifact/model/AdamW/RNG、51接续和6saved forward只读audit通过，root已亲读三完整compact曲线/实际45ordinary配对/12FIT标签路径诊断；reviewed_jobs已关闭。审计仅标量float32顺序修复，原FAILED保留、0optimizer/0重训；不是全优化轨迹重建。best对strong两小正一负且条件CI全含0，dev0后期上下文响应增加但inner跌、dev1/2近常数，没有合格候选/新ZIP。当前全部本任务NN正常结束，不能称在训或daemon故障。下一rank_geometry_recovery_v1正在源码/公式/工程检查准备，未freeze/未训练：单view RNC target-distance监督与literal weighted FIT值输出、same-init MAE control；18有限新链须root实际数学/隔离/恢复门禁后独立freeze再唯一启动，不能扫旧margin参数。09点冻结优先/11点交付并只删除cpu-10-3-11不变。以下历史在训描述过时。\n\n')
    supervisor=ROOT/'SUPERVISOR.txt'
    supervisor.write_text(prefix+supervisor.read_text(encoding='utf-8'),encoding='utf-8')
    print(json.dumps(dict(completed=True,review_sha256=result['root_terminal_review_sha256'],reviewed_jobs_sha256=sha(PHASE/'reviewed_jobs.json'),best_delta_strong=[v['best_delta_strong'] for v in folds.values()],latest_delta_strong=[v['latest_delta_strong'] for v in folds.values()],new_candidate=False),ensure_ascii=False))
if __name__=='__main__':main()
