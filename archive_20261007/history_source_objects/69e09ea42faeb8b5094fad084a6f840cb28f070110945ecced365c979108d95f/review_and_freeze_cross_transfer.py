"""Root review of a fixed cross-risk supervision intervention and real engineering gates."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib
import numpy as np
from controller import read,save
from freeze_batch import freeze
ROOT=Path(__file__).resolve().parent
D=ROOT/'line_mechanism/interaction_depth/variable_projection_audit/cross_transfer'


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    tests=read(D/'TEST_REPORT.json');smoke=read(D/'WORKER_SMOKE.json')
    cold=read(D/'ACCEPTED_BODY_COLD.json');independent=read(D/'review/SOURCE_REVIEW.json')
    assert tests['status']=='PASS_SYNTHETIC_ONLY' and tests['tests_passed']==12
    assert not independent['source_blockers']
    assert independent['source_sha256']['cross_transfer_cp.py']==sha(D/'cross_transfer_cp.py')
    assert tests['source_hashes']['cross_transfer_cp.py']==sha(D/'cross_transfer_cp.py')
    assert tests['source_hashes']['test_cross_transfer.py']==sha(D/'test_cross_transfer.py')
    names=('cross_transfer_cp.py','profiled_cp_lad.py','bounded_lad.py','tensor_anova.py','model_common.py')
    for n in names:
        assert sha(D/n)==smoke['source_hashes'][n]
        assert sha(D/n)==tests['source_hashes'][n]
    assert smoke['status']=='PASS_ACTUAL_WORKER_ENGINEERING' and len(smoke['smokes'])==2
    assert smoke['worker_sha256']==sha(ROOT/'worker_template.py')
    assert cold['status']=='PASS_FIT_ONLY_ACCEPTED_BODY_COLD_LOAD' and cold['actual_accepted']==1
    assert cold['cold_process_bitwise_equal'] and not cold['query_labels_read_or_used']
    assert cold['source_sha256']==sha(D/'cross_transfer_cp.py')
    assert all(s['cold_process_bitwise_equal'] and s['parent_Iron_bitwise_same'] for s in smoke['smokes'])
    partitions=[]
    for fold in ('dev0','dev1'):
        p=ROOT/'data/parents_w07'/fold/'predictions.npz'
        with np.load(p,allow_pickle=False) as z:
            a,b,tr,va=(z[k].astype(int) for k in ('selection_train_idx','selection_valid_idx','train_idx','valid_idx'))
            assert not len(np.intersect1d(a,b)) and not len(np.intersect1d(tr,va))
            assert set(a).union(b)==set(tr)
        partitions.append(dict(fold=fold,parent_predictions_sha256=sha(p),
            selection_rows=[len(a),len(b)],refit_rows=[len(tr),len(va)],
            inner_fit_query_disjoint=True,outer_fit_query_disjoint=True,inner_union_equals_outer_fit=True))
    bindings=read(D/'SOURCE_BINDINGS.json')
    bound=[]
    def verify(v):
        if isinstance(v,dict):
            if 'path' in v and 'sha256' in v:
                assert sha(v['path'])==v['sha256'];bound.append(v['path'])
            for x in v.values():verify(x)
        elif isinstance(v,list):
            for x in v:verify(x)
    verify(bindings)
    review=dict(time=datetime.now(timezone.utc).isoformat(),
        status='ROOT_APPROVED_FIXED_CROSS_TRANSFER_PROTOCOL_NOT_YET_FROZEN',
        root_personally_read_source_protocol_tests_actual_selection_refit_curves=True,
        module_sha256=sha(D/'cross_transfer_cp.py'),
        source_files={n:sha(D/n) for n in names},
        synthetic_report_sha256=sha(D/'TEST_REPORT.json'),
        actual_worker_report_sha256=sha(D/'WORKER_SMOKE.json'),
        actual_nonzero_body_cold_sha256=sha(D/'ACCEPTED_BODY_COLD.json'),
        independent_source_review_sha256=sha(D/'review/SOURCE_REVIEW.json'),
        independent_review_is_pre_test_extension_timepoint=True,
        root_closed_test_gaps=['injected both LP failure restores','cross_body query-label invariance',
            'independent end-to-end zero-budget B14 control','actual fit-only accepted-body cold serving'],
        test_fixture_failure_preserved='Root first asserted random 18-row synthetic refit had accepted steps. '
            'It had zero accepted steps, so that unvalidated assumption failed before save. '
            'Current synthetic cold test uses an explicitly controlled nonzero body perturbation; '
            'actual accepted-step serving was separately executed on lawful fit with a forced one-step '
            'engineering budget. That forced budget is not a candidate or selected score.',
        verified_history_bindings=len(set(bound)),partition_checks=partitions,
        smoke_scientific_limits='Full8-step dev0 engineering run selected native -1 for both arms. '
            'Body accepted4 cross-risk reductions and stopped on rejected step5; internal risk did not '
            'beat native. No outer score was evaluated. No inferred generalization gain.',
        change='HeadA fitted on A predicts B and vice versa. Stopped-head proposal is re-solved '
            'and accepted only by actual cross fit-risk descent; deploy separately solved full-fit head.',
        unchanged='Existing CP graph, warm40 seed261003, fixed native raw-head L1 budget; parent Iron retained.',
        boundary='Warm/body/preprocessing saw all current-fit labels. This is a fit-internal objective, '
            'not OOF teacher, strict sample exclusion, new holdout or full implicit-gradient algorithm.',
        exact_controls='cross_fixed versus cross_body, two reused matched W07 folds. No radius/steps/seed sweep.',
        formal_training_started=False,new_candidate=False,official_scores_used=False)
    save(ROOT/'reviews/B15_CROSS_TRANSFER_ROOT_ENGINEERING_REVIEW.json',review)
    plan=read(ROOT/'RESEARCH_PLAN.json')
    plan['current_structural_depth']=('94 completed formal jobs root reviewed. B14 active fit optimization fails outer transfer. '
        'B15 changes supervision to fit-internal complementary-head transfer, same CP graph. '
        '12 synthetic contracts, actual two-arm selection/refit and separate accepted-step cold serving pass. '
        'Fixed paired pilot now approved to freeze; no candidate or gain claim.')
    plan['latest_causal_followup']=dict(status='ROOT_APPROVED_FIXED_CROSS_TRANSFER_PILOT_TO_FREEZE',
        directory=str(D.relative_to(ROOT)),formal_training_started=False,new_candidate=False,
        root_review='reviews/B15_CROSS_TRANSFER_ROOT_ENGINEERING_REVIEW.json',
        module_sha256=sha(D/'cross_transfer_cp.py'),
        no_honest_OOF_or_fresh_holdout_claim=True,
        earlier_full_dev0_engineering_selected_native=True)
    save(ROOT/'RESEARCH_PLAN.json',plan)
    arms=[('CPK0_CrossHeadFrozen','cross_fixed'),('CPK1_CrossTransferBody','cross_body')]
    candidates=[dict(experiment_id=eid,module='cross_transfer_cp.py',config=dict(arm=arm),
        family='fit_internal_cross_transfer_CP_body',
        exact_control=None if i==0 else arms[0][0],
        research_parent='B14 active exact fit-descent but failed outer transfer',
        order=1400+i,estimated_seconds=180,
        causal_change='Same CP graph; opposite-fit-half head-transfer objective and actual re-solved '
            'cross-risk acceptance replace in-sample profiled fit-risk body descent. '
            'Warm/body see all fit labels; full-fit head serves; stopped-head proposal only.')
        for i,(eid,arm) in enumerate(arms)]
    freeze(candidates,{n:D/n for n in names},'B15_fit_internal_cross_transfer_CP','structural_child')
    frozen=read(ROOT/'jobs/CPK1_CrossTransferBody_dev0.json')
    review['subsequent_lifecycle']=dict(formal_source_hash=frozen['source_hash'],
        formal_jobs_frozen=4,phase='FROZEN_QUEUE_STATE_SEE_SNAPSHOT',result_review_pending=True)
    save(ROOT/'reviews/B15_CROSS_TRANSFER_ROOT_ENGINEERING_REVIEW.json',review)
    plan['latest_causal_followup'].update(status='B15_FROZEN_FORMAL_PAIRED_PILOT_RESULTS_PENDING',
        formal_source_hash=frozen['source_hash'],formal_jobs_frozen=4,formal_training_started='see snapshot')
    plan['current_structural_depth']=('94 completed formal jobs root reviewed. B14 fit-risk recipe rejected. '
        'B15 actual cross-risk supervision is independently frozen for4 formal jobs; snapshot governs queued/running/completed. '
        'Both reused folds compare exact frozen control and matched W07; no new candidate.')
    save(ROOT/'RESEARCH_PLAN.json',plan)
    p=ROOT/'SUPERVISOR.txt';lines=p.read_text('utf-8').splitlines()
    lines.insert(1,datetime.now().strftime('%Y-%m-%d %H:%M')+
        '最新B15覆盖：94正式job全root审阅，cross_transfer source af672906be42fc9d59c4c3037b9e07651ffac68e917a768c7edb9d5e72756d99 '
        '亲读并12synthetic/两臂实际worker与另一个fit-only接受1步冷加载通过，独立source review0阻断。'
        '完整dev0工程两臂选native-1，body crossrisk真实4步下降后第5拒绝，不能称收益；测试18行未接受步的错误断言留证，'
        '已用明确非零扰动synthetic及真实接受步冷加载补足。B15同CP改监督为halfA→B/B→A transfer-risk，'
        'warmbody全fit标签可见，不是honest OOF/新留出，stop-head只是proposal须实际重解下降。'
        'cross_fixed/cross_body dev0/dev1四formal job独立freeze，source '+frozen['source_hash']+
        '，实际queue/running/completed看snapshot，尚无候选。先读新results与曲线再diagnose，不能扫步数/radius/seed/lr。'
        '本任务controller不重启，旧目录/其他AI不触碰。报告reviews/B15_CROSS_TRANSFER_ROOT_ENGINEERING_REVIEW.json。')
    p.write_text('\n'.join(lines)+'\n','utf-8')


if __name__=='__main__':main()
