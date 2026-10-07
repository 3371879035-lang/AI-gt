"""Record the complete causal teacher-world serving intervention, not a gain."""
from pathlib import Path
from datetime import datetime, timezone, timedelta
import json, hashlib
import numpy as np
from record_completed_reviews import record

ROOT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text('utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def put(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n','utf-8')

def main():
    prefix=['WORLD_I0_FrozenTeacherCommittee','WORLD_I1_SharedBranchTeacherServing']
    results=[];controls=[]
    for fold in ('dev0','dev1'):
        for eid in prefix:
            key=eid+'_'+fold;p=ROOT/'results'/(key+'.json')
            if not p.exists():return print('Formal result pending; no review recorded')
            r=read(p);j=read(ROOT/'jobs'/(key+'.json'));assert r['status']=='completed'
            assert r['source_hash']==j['source_hash']
            for name,h in j['source_files'].items():assert sha(Path(j['source_directory'])/name)==h
            c=read(r['curves_path']);assert not c['outer_labels_used_for_selection']
            assert r['selected_settings']['epochs']==0
            if eid==prefix[1]:
                rows=c['selection'];assert len(rows)==6 and rows[-1]['epoch']==5
                assert rows[-1]['OOF_fit_Time_WMAPE']<rows[0]['OOF_fit_Time_WMAPE']
                assert all(x['inner_teacher_world_Time_MAE']>rows[0]['inner_teacher_world_Time_MAE'] for x in rows[1:])
                assert all(x['update']['accepted'] and x['update']['actual_parameter_movement_L2']>0 for x in rows[1:])
            results.append(dict(job_id=key,result_sha256=sha(p),curves_sha256=sha(r['curves_path']),
                source_hash=r['source_hash'],delta_vs_matching_W07=r['score_delta_vs_same_local_parent'],
                selected_settings=r['selected_settings'],selection=c['selection'],refit=c['refit']))
        paths=[ROOT/'artifacts'/(eid+'_'+fold)/'predictions.npz' for eid in prefix]
        with np.load(paths[0]) as a,np.load(paths[1]) as b:identical=bool(np.array_equal(a['pred'],b['pred']))
        assert identical
        controls.append(dict(fold=fold,learned_and_frozen_predictions_bitwise_equal=identical,learned_gain=0))
    diagnosis=('B12 changes the actual complete19 serving graph, using each of three current-fit row-excluding teacher worlds and shared798-parameter branch-log shifts before physical prediction averaging. Its actual frozen committee differs from full W07 by -0.004196089463/+0.003340612669 local points. Learned arms select epoch0 on both reused folds and are bitwise identical to those frozen controls: zero learned gain. Actual accepted raw-fit risks fall from0.03634099 to0.03609447 and0.03784511 to0.03752549, while internal teacher-world MAEs increase from5.0450705 to5.0529470 and4.7351204 to4.7551013. Matching serving teacher size does not rescue this branch learning recipe. Retire without seed/step/penalty/lr sweeps. Neither the preexisting dev1 static averaging difference nor train-risk descent is a new candidate. Self-inclusion/teacher-size and single-world-vs-three-world averaging remain jointly changed; no proof of irreducible noise or of failure of every independent representation.')
    record('complete_teacher_world_serving_two_fold','complete_teacher_world_serving_boundary',prefix,
        'reject_recipe',diagnosis,prefix[1])
    report=dict(time=datetime.now(timezone.utc).isoformat(),decision='reject_recipe_no_learned_gain',
        source_and_formal_curves_verified=True,root_read_actual_source=True,root_read_representative_curves=True,
        results=results,exact_control_checks=controls,causal_diagnosis=diagnosis,
        local_only=True,development_reused=True,new_candidate=False,official_scores_used=False)
    put(ROOT/'reviews/B12_TEACHER_WORLD_ROOT_RESULTS.json',report)
    plan=read(ROOT/'RESEARCH_PLAN.json')
    plan['current_structural_depth']='All84 formal jobs through B12 completed and personally reviewed; no new learned matching-parent gain. B12 teacher-world serving learns actual fit updates but selects epoch0 on both folds and exactly equals its frozen committee.'
    plan['B12_feedback']=diagnosis
    plan['latest_causal_followup']=dict(status='INDEPENDENT_DATAAWARE_ARCHITECTURE_COVERAGE_AUDIT_AND_IMPLEMENTATION_PENDING',
        formal_training_started=False, conditional_signal_review='reviews/FIT_CONTAINED_SIGNAL_ROOT_REVIEW.json',
        formal_teacher_world_review='reviews/B12_TEACHER_WORLD_ROOT_RESULTS.json',
        next_steps=['Audit exact historical TD-S/robustNTP coverage before any complete data-aware independent architecture',
        'Actual from-scratch initialization/activation/regularization graph control requires source, tests, bounded worker and cold-load review',
        'Prepare aggregate CPU-to-GPU handoff; no GPU launched or claimed gain'])
    put(ROOT/'RESEARCH_PLAN.json',plan)
    p=ROOT/'SUPERVISOR.txt';lines=p.read_text('utf-8').splitlines()
    marker=datetime.now(timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M')+'最新B12覆盖：'
    lines=[x for x in lines if '最新B12覆盖：' not in x]
    lines.insert(1,marker+'84正式job全完成亲读审阅。B12独立冻结source22f7f1d621b295f31a2b85047b55162f8d8def13faae6e9b02828eb9ab72c13b：3个真实完整19 teacher-world各自exp重组再平均；共享798参数。不改变OOF单world训练、全量query标签禁用。Frozen相对W07 -0.00419609/+0.00334061；learned两fold选epoch0且逐位等frozen，内部MAE持续升而fit风险降，当前配方拒绝不扫seed/lr/step/penalty，无新候选。current-fit内条件信号诊断509路径绑定已核验：非线性median两fold均负，STOP；小样本低功效不能证明噪声下界。mechanism_depth_models在line_mechanism/independent_dataaware审计旧15个TD-S正式结果，完整TD的数据依赖初始化/parametric activation/PBLD/正则schedule若真正未覆盖才实现，不重做旧TD-S；仍审计实现，无正式freeze。compute_depth_audit在gpu_handoff只做迁移说明不启动GPU。两个代理工作中不重复唤醒；其他目录/进程保持独立。')
    p.write_text('\n'.join(lines)+'\n','utf-8')
    print(json.dumps(dict(reviewed_jobs=len(read(ROOT/'reviewed_jobs.json')),formal_teacher_world_jobs=4,learned_gain=0,new_candidate=False)))

if __name__=='__main__':main()
