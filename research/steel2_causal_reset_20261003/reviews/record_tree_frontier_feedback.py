"""Save current facts and reviewed publication whitelist; no scientific reruns."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,sha,now
if __name__=='__main__':
    state=read(ROOT/'CURRENT_STATE.json');state['time']=now();state['tree_frontiers']={
        'forest_cascade':dict(status='completed_root_reviewed_internal_pair',review='reviews/FOREST_CASCADE_ROOT_ENGINEERING_RESULT_REVIEW.json',actual_tree_fits=768,candidate=False),
        'leaf_competition':dict(status='completed_root_reviewed_internal_pair',review='reviews/LEAF_COMPETITION_ROOT_ENGINEERING_RESULT_REVIEW.json',actual_epochs=368,candidate=False)}
    state['active_proposal_models']=['model_dream/after_forest_cascade_feedback','model_dream/after_leaf_competition_feedback']
    state['next_model_authored_hypotheses']={'after_forest_cascade_feedback':'Model-selected fit-only privileged Iron label teacher distillation with no queryIron/servingIron; still source/history audit, not actual fit','after_leaf_competition_feedback':'Independent model absorbing complete tree competition feedback; next mechanism not yet known'}
    state['actual_jobs_running_at_update']=0;state['new_candidate_packages']=0;put(ROOT/'CURRENT_STATE.json',state)
    plan=read(ROOT/'RESEARCH_PLAN.json');plan['latest_update_utc']=now();plan['latest_model_selected_source']=state['active_proposal_models'];plan['current_internal_frontiers']='Both bounded new treepairs rootreviewed. Cascade weakcontrol12.0625→10.1651min; leafcompetition6.2490→5.9859min, matchingW074.98994. Fixed pilotsSTOP, newmodel proposals pending, no actual fits in newpaths.';put(ROOT/'RESEARCH_PLAN.json',plan)
    (ROOT/'CURRENT_REPORT.txt').write_text('钢铁2当前状态 '+now()+'\n\n32正式任务completed/0failed全部root审。A/C/Hodge/localRFM及新DeepForest启发多层森林、GRANDE启发叶条件竞争，两臂实际完整内部selection→ownfitrefit均已审源/全部曲线/冷加载。无新候选ZIP或官方收益；官方96.5136只归档。\n\n多层森林实际6层768树，最后内部10.1651分钟优于零增强12.0625，仍不及4.98994父。叶竞争实际4fits368epochs，选102轮5.9859分钟，uniform选47轮6.2490，仍弱父；同epoch47反而更差，不能把选后差称同clock因果收益。数值/内存/持久化健康不证明泛化。\n\n两个独立gpt-6.1-sol提案模型已收到真实完整反馈，正在after_forest_cascade_feedback和after_leaf_competition_feedback重新选机制、读历史和作者开源。前者选训练内Iron特权监督蒸馏，仍SOURCE审计，query/serving绝不读取真实Iron；后者下一机制未知。不是数值预测网络自身联网。\n\n允许未知但合理的新结构有限pilot，不要求事前证实收益，不重复失败seed/lr救援。20/22核全机准入、native1、5GiB保留，实际短任务已退出CPU回落，不假称20核占满。其他AI不改停。实时监控runtime/OPEN_FRONTIERS_SNAPSHOT.json；发布以PUBLICATION_STATE为准。\n','utf8')
    with (ROOT/'SUPERVISOR.txt').open('a',encoding='utf8') as f:f.write('\n最新覆盖 '+now()+': DeepForest cascade和GRANDE leafcompetition两个内部pair已实际完成/root全曲线审，真实768treefits/368epochs，无候选，sourcegate和resultreviews见reviews。actual已自然退出，不重复。两个模型接完整反馈，新source仅after_forest_cascade_feedback/after_leaf_competition_feedback；A暂选fit-only privilegedIron蒸馏，尚无sourcegate/actual，B下一机制未知。不能把旧目录SOURCE_ONLY摘要当当前状态。先snapshot+monitor；未知结构可有限试，不要求事前收益证明，不扫失败参数。\n')
    approved=read(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json');entries={e['path']:e for e in approved}
    new=['reviews/launch_forest_cascade_actual.py','reviews/FOREST_CASCADE_SOURCE_ROOT_REVIEW.json','reviews/review_forest_cascade_actual.py','reviews/FOREST_CASCADE_ROOT_ENGINEERING_RESULT_REVIEW.json','reviews/launch_leaf_competition_actual.py','reviews/LEAF_COMPETITION_SOURCE_ROOT_REVIEW.json','reviews/LEAF_COMPETITION_INDEPENDENT_SOURCE_REVIEW.json','reviews/review_leaf_competition_actual.py','reviews/LEAF_COMPETITION_ROOT_ENGINEERING_RESULT_REVIEW.json','reviews/monitor_open_frontiers.py','reviews/record_tree_frontier_feedback.py']
    A='model_dream/after_local_rfm_feedback/'
    new += [A+n for n in ['main.py','test_synthetic.py','PROPOSAL.json','SYNTHETIC_REPORT.json','HISTORY_BINDINGS.json','PRIMARY_SOURCE_RECEIPT.json','actual_engineering/run.py','actual_engineering/COMPACT.json']]
    B='model_dream/after_hodge_feedback/'
    new += [B+n for n in ['leaf_competition.py','synthetic_contracts.py','numeric_contracts.py','PROPOSAL.json','SYNTHETIC_REPORT.json','NUMERIC_REPORT.json','actual_engineering/SOURCE/common.py','actual_engineering/SOURCE/launch.py','actual_engineering/SOURCE/worker.py','actual_engineering/SOURCE_CHECKS.json','actual_engineering/COMPACT/PAIRED.json']]
    for n in new:entries[n]=dict(path=n,sha256=sha(ROOT/n))
    put(ROOT/'PUBLICATION_APPROVED_SOURCE_FILES.json',list(entries.values()))
    print(dict(updated=now(),whitelisted_sources=len(entries),formal32_unchanged=True,actual_completed=True,new_proposals_only=True))
