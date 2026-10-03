"""Root review of actual cross-transfer curves, controlling graph and serving."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
from controller import read,save
from record_completed_reviews import record
ROOT=Path(__file__).resolve().parent
SOURCE='43e69711021ca58d0cc63f2a9a5a9393a38b00c95b7972f9864577dbe6963f35'
ARMS=['CPK0_CrossHeadFrozen','CPK1_CrossTransferBody']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    items=[];lookup={};pairs=[]
    for arm in ARMS:
        for fold in ('dev0','dev1'):
            p=ROOT/'results'/f'{arm}_{fold}.json';r=read(p)
            assert r['status']=='completed' and r['source_hash']==SOURCE
            assert not r['outer_labels_used_for_selection']
            cp=Path(r['curves_path']);curves=read(cp);stages={}
            for stage in ('selection','refit'):
                rows=curves[stage];d=curves[stage+'_diagnostics'];certs=[]
                assert len(d['warm'])==40
                compact=[]
                for row in rows:
                    if row.get('accepted'):
                        assert row['cross_transfer_after']<row['cross_transfer_before']-1e-8
                    if row.get('full_head_certificate'):certs.append(row['full_head_certificate'])
                    if row.get('split_head_certificates'):certs+=row['split_head_certificates']['certificates']
                    for trial in row.get('proposal_trials',[]):certs+=trial['certificates']['certificates']
                    compact.append({k:v for k,v in row.items() if k not in
                        ('full_head_certificate','split_head_certificates','proposal_trials')})
                assert all(c['success'] for c in certs)
                assert sum(bool(row.get('accepted')) for row in rows)==d['actual_steps_accepted']
                stages[stage]=dict(curves=compact,diagnostics={k:v for k,v in d.items() if k!='warm'},
                    certificate_count=len(certs),all_certificate_success=True,
                    max_certificate_error=max((max(c['checks'].values()) for c in certs),default=0.0))
            assert not any('selection_time_wmape' in row for row in curves['refit'])
            items.append(dict(job_id=r['job_id'],source_hash=SOURCE,result_sha256=sha(p),
                curves_sha256=sha(cp),model_sha256=r['model_sha256'],prediction_sha256=r['prediction_sha256'],
                outer=r['metrics'],same_fold_W07=r['parent_metrics'],train=r['train_metrics'],
                inner=r['selection_metrics'],selected_budget=r['selected_settings']['epochs'],
                delta_vs_W07=r['score_delta_vs_same_local_parent'],seconds=r['seconds'],stages=stages))
            lookup[arm,fold]=r
    for fold in ('dev0','dev1'):
        fixed,body=[lookup[a,fold] for a in ARMS]
        previous=read(ROOT/'results'/f'CPJ0_NativeWarmControl_{fold}.json')
        pairs.append(dict(fold=fold,body_minus_fixed_local_score=body['metrics']['score']-fixed['metrics']['score'],
            body_minus_native_local_score=body['metrics']['score']-previous['metrics']['score'],
            fixed_matches_previous_B14_bounded_head_metrics=
                fixed['metrics']==read(ROOT/'results'/f'CPJ1_BoundedHeadControl_{fold}.json')['metrics']))
    diagnosis=('B15 changes same-CP training objective to complementary fit-half head transfer; '
        'stopped-head body proposals are validated by actual re-solved cross fit-risk. '
        'Selection accepts4/6 steps then rejects trial5/7; cross risk drops0.03583410 to0.03556904 '
        'and0.03751634 to0.03697704. All convex certificates pass. Dev0 internally chooses native-1 '
        'and exactly retains its weak control; dev1 chooses5 and fresh refit accepts5. '
        'Dev1 body improves fixed bounded-head control by0.0016092507 local points, but worsens '
        'native warm control by0.0004555108. Absolute matched W07 deltas-0.2640341173/-0.3709320701 '
        'remain negative. This is active learning with limited control improvement on one reused fold, '
        'not a strong-parent gain, robust candidate or official improvement. Retire this cross-transfer '
        'recipe without radius/step/seed/width/lr sweeps. Full-fit warm/body already saw all training '
        'labels; complementary head labels do not make the criterion honest OOF. The smooth CP '
        'starting point remains weak, and improving its head/body fit does not reliably transfer. '
        'No inference of an irreducible-noise bound or failure of all independent models. '
        'Next source-only hypotheses are conditional branching via differentiable oblivious trees '
        'and the lawful strong parent body-tangent feature space, each requiring completed-source '
        'history audit before claiming a new graph or implementing formal training.')
    save(ROOT/'reviews/B15_CROSS_TRANSFER_ROOT_RESULT_REVIEW.json',dict(
        time=datetime.now(timezone.utc).isoformat(),status='ROOT_REVIEWED_ACTIVE_CROSS_RISK_NO_STRONG_PARENT_GAIN',
        root_personally_read_all_results_and_selection_refit_curves=True,
        source_hash=SOURCE,local_only=True,dev_reused=True,candidate=False,
        official_scores_used_for_fit_calibration_reward=False,
        control_comparisons=pairs,evidence=items,diagnosis=diagnosis))
    record('cross_transfer_CP_two_fold','fit_internal_cross_transfer_CP_body',ARMS,
        'reject_recipe',diagnosis,'CPK1_CrossTransferBody')
    plan=read(ROOT/'RESEARCH_PLAN.json')
    plan['B15_feedback']=diagnosis
    plan['current_structural_depth']=('98 completed formal jobs root reviewed. B15 actual cross-risk body learning '
        'does not beat matched W07; dev0 native fallback, dev1 small gain over weak bounded-head but worse native. '
        'Reject recipe. Conditional oblivious-tree routing and strong-parent body-tangent source coverage '
        'are being audited in independent directories; no new formal worker or candidate.')
    plan['latest_causal_followup']=dict(status='TWO_DISTINCT_REPRESENTATION_HISTORY_SOURCE_AUDITS_PENDING',
        directories=['line_mechanism/oblivious_tree','line_parent_audit/tangent_audit'],
        old_completed_root_review='reviews/B15_CROSS_TRANSFER_ROOT_RESULT_REVIEW.json',
        not_new_until_actual_history_verified=True,formal_training_started=False,new_candidate=False,
        root_source_tests_actual_worker_coldload_required_before_freeze=True)
    save(ROOT/'RESEARCH_PLAN.json',plan)
    p=ROOT/'reviews/B15_CROSS_TRANSFER_ROOT_ENGINEERING_REVIEW.json';gate=read(p)
    gate['approval_status_is_historical_timepoint']=True
    gate['subsequent_lifecycle']=dict(formal_source_hash=SOURCE,formal_jobs_completed=4,
        result_review='reviews/B15_CROSS_TRANSFER_ROOT_RESULT_REVIEW.json',scientific_outcome='REJECTED_NO_CANDIDATE')
    save(p,gate)
    p=ROOT/'SUPERVISOR.txt';lines=p.read_text('utf-8').splitlines()
    lines.insert(1,datetime.now().strftime('%Y-%m-%d %H:%M')+
        '最新B15完成覆盖：98正式job已全root亲读source/results/selection-refit曲线并审阅；'
        'crossrisk真实接受4/6步下降后拒绝5/7，dev0选native-1等control，dev1选5比弱headcontrol+0.00160925'
        '但比native-0.00045551、对同fold W07两fold-0.264034/-0.370932，配方拒绝不扫radius/step/seed/lr。'
        '没有新候选；无queue/在训，controller健康。oblivious_tree_depth在line_mechanism/oblivious_tree'
        '仅查真实历史soft/oblivious/NODE图和官方作者源，确未覆盖才做source+synthetic；'
        'parent_tangent_coverage在line_parent_audit/tangent_audit只审计强合法19父BODY梯度/kernel'
        '与旧hidden-linear/branchlog/NTK真实completed覆盖、CPU边界，不开真实模型/训练。'
        '两代理工作中不重复唤醒；旧完成代理不重叫。root须读实际history/source/tests，再授权boundedworker'
        'selection→refit冷加载后freeze；现在均不是新formal训练。报告reviews/B15_CROSS_TRANSFER_ROOT_RESULT_REVIEW.json。')
    p.write_text('\n'.join(lines)+'\n','utf-8')
    print(dict(reviewed=len(read(ROOT/'reviewed_jobs.json')),pairs=pairs,candidate=False))


if __name__=='__main__':main()
