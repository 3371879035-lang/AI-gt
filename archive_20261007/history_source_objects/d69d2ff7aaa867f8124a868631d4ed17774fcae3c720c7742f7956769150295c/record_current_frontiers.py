"""Refresh current evidence without changing scientific outcomes or live sources."""
from pathlib import Path
import json,sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from runner import read,put,now,snapshot
s=snapshot();state=read(ROOT/'CURRENT_STATE.json');t=now()
state.update(time=t,status='ACTIVE_MODEL_OPEN_STRUCTURAL_FRONTIERS',
    formal_jobs_completed=s['counts']['completed'],formal_jobs_running=s['counts']['running'],
    formal_jobs_queued=s['counts']['queued'],reviewed_family_events=len(read(ROOT/'REVIEW_LEDGER.json',[])),
    resources=s['resources'],user_CPU_authorization='20 of22 logical cores; measured all-machine admission;5GiB reserve',
    new_candidate_packages=0,new_official_score=None)
state['P8']=dict(status='complete_fixed_recipe_rejected',jobs=4,root_review='reviews/CONTRACTIVE_DEPTH_ROOT_RESULT_REVIEW.json',
    tied_depth_vs_W07_local_delta=[-.5694691414931867,-.6784206943063396],
    tied_depth_vs_onepass_local_delta=[.1764963958634951,-.0215284432914871],fresh_cold_bitwise_jobs=4)
state['P9']=dict(status='complete_dev0_internal_pair_fixed_recipe_stopped',formal_jobs=0,
    root_review='reviews/MEDIAN_MEMORY_ROOT_ENGINEERING_RESULT_REVIEW.json',
    mean_inner_Time_MAE_min=7.6406768683,median_inner_Time_MAE_min=7.6862653660,parent_inner_Time_MAE_min=4.98993577,
    outer_labels_scored=False,not_convergence_proof=True)
state['P10']=dict(status='original_unchanged_four_job_family_frozen',
    jobs=read(ROOT/'model_dream/parallel_third_open/FORMAL_FREEZE.json')['jobs'],
    root_review='reviews/BERNSTEIN_IRON_ROOT_ENGINEERING_REVIEW.json',
    internal_both_weaker_than_W07=True,shape_constraint_inactive_on_observed_signed_trajectory=True,
    no_candidate_claim=True)
state['next_open_source']=dict(status='two_model_authored_helpers_in_preparation_after_feedback',
    sources=['model_dream/after_p8_feedback','model_dream/after_p9_feedback'],
    names=['Frozen component value/input-Jacobian supervision','Reciprocity-constrained anchor response transport'],
    actual_training_started=False,benefit_established=False)
put(ROOT/'CURRENT_STATE.json',state)
plan=read(ROOT/'RESEARCH_PLAN.json');plan.update(latest_update_utc=t,
    latest_model_selected_source=state['next_open_source']['sources'],
    CPU_authorization=state['user_CPU_authorization'],
    generalization_root_cause='Not established or solved. Negative recipes retire; new mechanisms are independently model-authored and reviewed before fit.')
plan['completed_parallel_families']=list(dict.fromkeys(plan['completed_parallel_families']+['reviews/CONTRACTIVE_DEPTH_ROOT_RESULT_REVIEW.json']))
put(ROOT/'RESEARCH_PLAN.json',plan)
report='''钢铁2：当前 CPU 并行与模型自主研究记录

用户明确允许22个逻辑核用20个。本任务已设总机CPU动态准入保留2核、5GiB内存，每worker1 native线程。实际占用与别的AI合计测量，不把20核授权写成20核持续满载。短训练结束会回落；当前缺少已就绪任务时不重复失败参数填CPU。

P8完整四正式任务已审源、results、全部selection/refit曲线和四fresh冷加载。16步相对1步控制一折+0.1764964本地分、另一折-0.0215284，仍均输匹配W07；固定图停止。P9两个dev0真实内部完整fit/refit已审，mean/median为7.64068/7.68627分钟，对W074.98994；无outer评分，不能称噪声下界或已经收敛。

P10独立模型冷Iron Bernstein两臂工程已真实完成706epochs，内部Iron26.9133/26.9768吨，对W0720.1116，Time严格父版本；形状控制两边实际均保持正增量，不单独把差异归因形状约束。依模型原固定预算只完成一次四job两fold正式比较，不追加参数/seed救援，也不称候选。

两个独立模型吸收真实P8/P9反馈后自行选不同的新监督/函数：P11冻结13神经分支的输出与输入Jacobian指导学生，只替换0.427679系数组件，不冒称完整19或纯压缩；另一条互易约束的样本响应差transport，固定fit-only anchors、纯served物理Time误差。当前正在写真实工程入口，源码和测试不等于实际训练，收益未知。完成root读入口后两个精确对照臂动态并行。

D1三臂全部真实结束审阅，实学BODY风险下降仍全部选择zero，固定recipe停止。完整反馈释放，未制造outer奖励。官方96.5136只归档，仍无新增候选ZIP或官方收益。

新增仅本次root，其他AI/钢铁/钢铁1/旧会话只读、不改停进程或Git。官方训练绑定及吨/分钟不变，query不fit/teacher/校准/epoch。2-dream继续，无固定截止。实时进程和任务以SNAPSHOT及各actual过程identity为准。
'''
(ROOT/'CURRENT_REPORT.txt').write_text(report,encoding='utf-8')
update='\n最新覆盖 '+t+': 20/22核授权已落SETTINGS.cpu_reserve_cores=2，按全机实际占用动态准入且RAM5GiB。28formal已全部root审阅，P8固定recipe STOP，P9完整dev0内部pair STOP无outer。P10工程706epochs完整source/curves/cold已root审，不称收益；原模型固定四job两fold已freeze，controller以runtime/controller.json实际identity为准。P11和response transport为反馈模型自主新源码，两个actual helper准备中，未root读批准前不实际fit。模型自身挑机制，不预设有限菜单；无新增官方收益或ZIP。前面旧24/source未执行状态已过时，当前优先SNAPSHOT/CURRENT_STATE。\n'
with (ROOT/'SUPERVISOR.txt').open('a',encoding='utf-8') as f:f.write(update)
print(json.dumps({'time':t,'formal_counts':s['counts'],'resources':s['resources']},ensure_ascii=False))
