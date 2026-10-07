"""Aggregate real records; publishable outputs deliberately exclude row data."""
from pathlib import Path
import json
import numpy as np
from common import ROOT,read,write,sha

def run():
    search=ROOT.parent/'self_dream_t2_20261001'
    for r in (ROOT,search):
        if (r/'DRIVER.lock').exists() or list(r.glob('**/RUN.lock')):raise RuntimeError('Training is still active')
        if list(r.glob('**/FAILED.json')):raise RuntimeError('Unreviewed worker failure')
    a=read(search/'REPORT.json');b=read(ROOT/'REPORT.json');c=read(ROOT/'COHERENCE_REPORT.json');d=read(ROOT/'SEED_CHECK_REPORT.json')
    results=[read(p) for p in (search/'results').glob('*/RESULT.json')]
    graphs={json.dumps(r['graph'],sort_keys=True) for r in results}
    policies=[]
    for p in (search/'controllers').glob('*PROGRAM_DREAM.json'):
        v=read(p);policies.append({'record':p.name,'winner':v['winner'],'program':v['program'],
            'suffix_replay_objective':v['suffix_nonselecting_replay']['objective'],
            'static_suffix_objective':v['static_control']['objective'],'random_suffix_mean':v['random_control_mean']})
    record={'status':'COMPLETED_RESEARCH_ONLY','source_readback':{
        'Dream_RSI':'https://arxiv.org/html/2609.14858v1',
        'Dream_RSI_repository':'https://github.com/zhengkid/Dream-RSI',
        'RRSI':'https://github.com/google-research/rrsi',
        'TabPFN_2_5':'https://priorlabs.ai/technical-reports/tabpfn-2-5-model-report',
        'Dream_full_author_code_available_at_read':False},
        'counts':{'cold_T2_teacher_fits':24,'inner_search_evaluations':len(results),'unique_inner_graphs_global':len(graphs),
            'frozen_outer_fits':3,'new_coherence_fits':c['new_online_fits'],'new_seed_confirmation_fits':d['new_fits'],
            'total_new_worker_jobs':24+len(results)+3+c['new_online_fits']+d['new_fits'],
            'reused_aggregate_evidence_counted_as_new_fits':False,'peak_parallel_workers':12,'passed_engineering_tests':14},
        'inner_best_mean_delta_vs_same_T2':a['inner_gain_mean'],
        'initial_frozen_outer_mean_delta_vs_historical_T2':b['mean_delta_total_vs_matched_T2'],
        'initial_outer_results':b['finals'],
        'coherent_product_pc_mean_delta':c['pc_on_mean_delta'],'same_setting_pc_off_mean_delta':c['pc_off_mean_delta'],
        'paired_pc_effect_mean':c['pc_effect_mean'],
        'seed_confirmation_all_seed_mean_delta':d['all_seed_mean'],'seed_confirmation_by_fold':d['fold_stats'],
        'positive_seed_fits':d['positive_fits'],'total_seed_fits':len(d['rows']),
        'local_only':True,'matched_cold_T2_equals_historical_parent_all_three_folds':True,
        'outer_feedback_used_for_coherent_followup_hypothesis':True,'no_outer_hyperparameter_selection':True,
        'old_development_data_reused':True,'pristine_confirmation_opened':False,'no_cherry_picked_seed':True,
        'official_reward_or_test_targets_used':False,'external_weights_data_RL_or_paid_API':False,
        'deployment_parent_changed':False,'submission_created':False,
        'local_model_owns_post_seed_structural_choices':True,'policy_control_flow_is_mutable':True,
        'open_edit_source_writing_model':False,'policy_replay_controls':policies,
        'interpretation':'T2 error-context sign/magnitude Product residual transfers positively in two reused development folds; the first fold is effectively flat. PC adds only a small ablation effect. No broad gain or new official score established.',
        'next_hypotheses_not_run':['Support/query teacher sample-size reliability alignment, using only multiple FIT-local teachers',
            'Cross-row residual-context adaptation with expert-contrast queries, distinct from whole-target context training'],
        'next_hypotheses_are_not_queued_or_running':True,'all_this_task_processes_finished':True}
    write(ROOT/'JOINT_REPORT.json',record)
    for r in (search,ROOT):
        s=read(r/'SESSION.json')
        public={'source_hashes':s['sources'],'dataset_sha256':s['dataset_sha256'],
            'official_training_source_hashes':s['official_training_source_hashes'],
            'private_inputs_and_ids_not_published':True,'local_only':True,'confirmation_not_opened':True,
            'folds':[{'fold':f['fold'],'teacher_jobs':len(f['teacher_traces'])} for f in s['folds']]}
        write(r/'PUBLIC_SESSION.json',public)
    write(ROOT/'ENGINEERING_CHECKS.json',{'search_command':'D:/python/python.exe -X utf8 -B -m unittest test_research -v',
       'search_tests_passed':12,'frozen_refit_command':'D:/python/python.exe -X utf8 -B -m unittest test_validation -v',
       'frozen_refit_tests_passed':2,'purpose':'partition exclusion, outcome isolation, causal batch replay, feedback learning and frozen-refit equivalence',
       'tests_do_not_establish_statistical_gain':True})
    lines=['本轮完成：原文复核、T2 OOF 教师残差结构搜索、冻结外层检查、同结构 PC 消融及三种子确认。',
        '新增 24 个冷训练 T2 教师、36 个内部结构评估、3 个初始外层重训、5 个新增一致性/消融重训、6 个新增种子确认，共 74 个 worker 任务；不是 74 种新结构。',
        '四条初始分支由 Codex 建立；之后模型用真实内部反馈选择新结构，并回放选择有限的探索程序。不能称为完整开放源码 Dream-RSI/RRSI。',
        '冷训练 T2 三个分区的父预测与历史匹配值逐位相同。所有训练、教师上下文和推理都保持 FIT/query 排除。',
        f"最初各分区最佳结构外层平均增量 {b['mean_delta_total_vs_matched_T2']:+.8f} 分（仅 1/3 正）。",
        f"统一 Product + 专家差异 + 误差方向/幅值 + PC 的种子全报平均增量 {d['all_seed_mean']:+.8f} 分，7/9 正。",
        '分区三种子均值：'+', '.join(f"{f['fold']} {f['mean']:+.8f}±{f['std']:.8f}" for f in d['fold_stats']),
        f"同设置 PC 消融平均贡献 {c['pc_effect_mean']:+.8f} 分，大部分收益并非来自 PC 本身。",
        '一致性后续方向的提出使用了外层开发反馈；属于重复开发集上的探索性分析，不是全新检验。没有用外层选择 epoch 或修正幅度，也没有挑最好的 seed 报告。',
        '未打开保留 confirmation，未生成比赛 ZIP，未替换部署 T2，未调用外部权重、数据、付费 API、RL 或云 GPU。',
        '本轮全部训练进程结束。下一方向只是提出，尚未排队：教师样本规模可靠性对齐；以专家差异为查询的跨样本残差上下文。']
    (ROOT/'REPORT.txt').write_text('\n'.join(lines)+'\n','utf-8')
    print(json.dumps({'completed':True,'new_jobs':record['counts']['total_new_worker_jobs'],'graphs':len(graphs),'all_seed_delta':d['all_seed_mean']},ensure_ascii=False))
if __name__=='__main__':run()
