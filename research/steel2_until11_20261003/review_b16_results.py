"""Root causal review of the completed held-world derivative calibration pilot."""
from pathlib import Path
import hashlib
from controller import read, save, now
from record_completed_reviews import record

ROOT=Path(__file__).resolve().parent
SOURCE='8312197c8dd5f5125d7877eed56611814b72b15ba8b89d0db279bae4e5176b6b'
ARMS=['WORLDJVP_M0_ZeroCommittee','WORLDJVP_M1_HeldHead']

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    evidence=[]; lookup={}; pairs=[]; total_cert=0
    independent=read(ROOT/'reviews/B16_INDEPENDENT_FORMAL_SOURCE_RESULT_REVIEW.json')
    assert independent['status']=='B16_VALID_COMPLETED_NEGATIVE_PAIRED_RESULT'
    for arm in ARMS:
        for fold in ('dev0','dev1'):
            rp=ROOT/'results'/f'{arm}_{fold}.json';r=read(rp);job=read(ROOT/'jobs'/rp.name)
            assert r['status']=='completed' and r['source_hash']==SOURCE
            assert not r['outer_labels_used_for_selection']
            assert not r['official_scores_used_for_fit_calibration_or_reward']
            assert sha(r['model_path'])==r['model_sha256']
            for n,h in job['source_files'].items():assert sha(Path(job['source_directory'])/n)==h
            cp=Path(r['curves_path']);c=read(cp);stages={}
            assert r['selected_settings']['stage']==(0 if arm==ARMS[0] else 1)
            for stage in ('selection','refit'):
                rows=c[stage];d=c[stage+'_diagnostics'];compact=[]
                assert len(rows)==3 and d['separate_world_beta'] and not d['parameter_coordinates_mixed']
                assert d['teacher_labels_exclude_own_calibration']
                if stage=='refit':assert d['selection_comparison'] is None
                for w in rows:
                    cert=w['solver_certificate']
                    if arm==ARMS[1]:
                        assert cert['converged'] and cert['lambda_l2']==.003 and cert['max_iterations']==30000
                        for error,bound in [('primal_l2','primal_tolerance'),('dual_l2','dual_tolerance'),
                            ('stationarity_beta_l2','stationarity_beta_tolerance'),('stationarity_z_linf','stationarity_z_tolerance')]:
                            assert cert[error]<=cert[bound]
                        assert w['beta_l2']>0 and w['fitted_calibration_Time_MAE']<w['zero_calibration_Time_MAE']
                        total_cert+=1
                    else:assert cert is None and w['beta_l2']==0
                    compact.append({k:v for k,v in w.items() if k!='calibration_rms'})
                stages[stage]=dict(worlds=compact,diagnostics=d)
            evidence.append(dict(job_id=r['job_id'],result_sha256=sha(rp),curves_sha256=sha(cp),
                model_sha256=r['model_sha256'],source_hash=SOURCE,outer=r['metrics'],
                matched_W07=r['parent_metrics'],fit=r['train_metrics'],inner=r['selection_metrics'],
                selected_settings=r['selected_settings'],seconds=r['seconds'],stages=stages))
            lookup[arm,fold]=r
    assert total_cert==12
    for f in ('dev0','dev1'):
        z,h=[lookup[a,f] for a in ARMS]
        assert h['metrics']['wmape_iron']==z['metrics']['wmape_iron']==h['parent_metrics']['wmape_iron']
        pairs.append(dict(fold=f,head_minus_zero_score=h['metrics']['score']-z['metrics']['score'],
            head_minus_W07_score=h['score_delta_vs_same_local_parent'],
            internal_Time_MAE_change=h['selection_metrics']['mae'][1]-z['selection_metrics']['mae'][1],
            outer_Time_MAE_change=h['metrics']['mae'][1]-z['metrics']['mae'][1],
            whole_refit_Time_MAE_change=h['train_metrics']['mae'][1]-z['train_metrics']['mae'][1]))
    diagnosis=('Per-teacher excluded-block physical HEAD calibration genuinely learns and all12 formal '
        'selection/refit certificates pass. Both reused internal comparisons select stage1, improving Time '
        'MAE0.00165636/0.02949587s, and each world own calibrated-block risk falls. Nevertheless fresh '
        'refit committee whole-fit MAE worsens0.03490528/0.04293989s and outer MAE worsens0.04896991/'
        '0.03484895s versus the exactzero committee. HEAD score versus zero is-0.01894549/-0.01370408; '
        'versus matched fullW07 -0.02314158/-0.01036347. This is valid learned negative evidence, not '
        'a solver, execution or metadata failure. Independent block calibration objectives and average '
        'committee service risk differ; that mismatch and limited correction transfer are supported '
        'candidate explanations, not separately identified causes. Parent representation remains fixed '
        'and teacher-size/exclusion co-vary. Retire current derivative-calibration recipe without '
        'rank/lambda/seed/tolerance/step scans. Static dev1zero benefit belongs to old B12, not this '
        'learner. No new candidate, official improvement or irreducible-noise bound. Formal worker '
        'reads outer labels only for final evaluation after internal choice/refit, unlike engineering '
        'NaN outer reader; never claim formal outer labels were unread. Next source-only hypothesis '
        'is an independent hard model tree with raw-field affine/LAD leaves and fit-target-driven '
        'regime splits, requiring actual old completed-graph coverage audit before implementation.')
    save(ROOT/'reviews/B16_HELD_HEAD_ROOT_RESULT_REVIEW.json',dict(
        status='ROOT_REVIEWED_CERTIFIED_HELD_HEAD_NO_TRANSFER_RECIPE_STOP',time=now(),
        root_personally_read_source_all_results_selection_refit_curves_and_certificates=True,
        source_hash=SOURCE,independent_review_sha256=sha(ROOT/'reviews/B16_INDEPENDENT_FORMAL_SOURCE_RESULT_REVIEW.json'),
        local_only=True,reused_development=True,new_candidate=False,certificates_passed=12,
        control_comparisons=pairs,evidence=evidence,diagnosis=diagnosis))
    record('held_world_physical_head_two_fold','per_teacher_excluded_physical_head_calibration',
        ARMS,'reject_recipe',diagnosis,ARMS[1])
    plan=read(ROOT/'RESEARCH_PLAN.json');plan['B16_feedback']=diagnosis
    plan['current_structural_depth']='102 formal jobs completed/root reviewed; B16 active held-world correction learned but lost both exact controls and matched W07. Current recipe STOP; independent hard model-tree completed-history audit pending, not trained or a candidate.'
    plan['latest_causal_followup'].update(status='B16_COMPLETED_REJECTED_HARD_MODEL_TREE_SOURCE_AUDIT_PENDING',
        formal_training_started=False,formal_jobs_completed=4,new_candidate=False,
        result_review='reviews/B16_HELD_HEAD_ROOT_RESULT_REVIEW.json',
        next_directory='line_mechanism/hard_model_tree',next_stage='source_history_audit_only')
    save(ROOT/'RESEARCH_PLAN.json',plan)
    gate=read(ROOT/'reviews/HONEST_WORLD_TANGENT_ACTUAL_ROOT_REVIEW.json')
    gate['approval_status_is_historical_timepoint']=True
    gate['subsequent_lifecycle']=dict(formal_jobs_completed=4,formal_source_hash=SOURCE,
        result_review='reviews/B16_HELD_HEAD_ROOT_RESULT_REVIEW.json',scientific_outcome='REJECTED_NO_CANDIDATE')
    save(ROOT/'reviews/HONEST_WORLD_TANGENT_ACTUAL_ROOT_REVIEW.json',gate)
    p=ROOT/'SUPERVISOR.txt';line=now()+' 最新B16正式结果：102job全root亲读source/results/selection-refit曲线和12cert并审阅。HEAD两fold内部均选1且自身heldcal降，但对zero分差-0.01894549/-0.01370408、对W07-0.02314158/-0.01036347；committee wholefit也升，当前配方STOP不扫参数/seed/tolerances。有效负证据不是工程失败；formal outer只在固定选择/refit后评价，不能沿用engineering outerNaN未读措辞。没有新候选/queue/在训。parent_tangent_coverage正在hard_model_tree仅查真实completed硬分区+affine/LAD叶覆盖；未覆盖才source-only提案，非旧softtree embedding或metric affine重名，不重复唤醒正在工作代理。官方作者Cubist规则线性叶架构资料已查，只借架构不安装依赖/外部数据权重。\n'
    p.write_text(line+p.read_text('utf-8-sig'),'utf-8')
    print(dict(reviewed=102,certificates=total_cert,decision='reject_recipe',new_candidate=False))

if __name__=='__main__':main()
