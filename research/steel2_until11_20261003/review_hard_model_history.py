"""Root-read historical graph audit; no arrays, numerical imports or training."""
from pathlib import Path
import hashlib, json
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
AUDIT = ROOT / 'line_mechanism/hard_model_tree/HISTORY_AUDIT_AND_PROPOSAL.json'

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    report = json.loads(AUDIT.read_text('utf-8'))
    assert report['status'] == 'STOP_ORDINARY_HARD_AFFINE_MODEL_TREE_ALREADY_COMPLETED'
    verified = []
    for source in report['sources']:
        assert sha(source['path']) == source['sha256'], source['path']
        verified.append(source)
    jobs = []
    for row in report['completed_jobs']:
        for kind in ('result', 'job', 'curves'):
            assert sha(row[kind+'_path']) == row[kind+'_sha256'], row['job']
        result = json.loads(Path(row['result_path']).read_text('utf-8'))
        curve = json.loads(Path(row['curves_path']).read_text('utf-8'))
        assert result['status'] == 'completed'
        assert result['source_hash'] == row['source_hash']
        assert result['score_delta_vs_same_local_parent'] == row['delta_vs_local_parent']
        jobs.append(dict(job=row['job'], source_hash=row['source_hash'],
            same_local_parent_delta=row['delta_vs_local_parent'],
            selected_settings=row['selected_settings'],
            result_sha256=row['result_sha256'], curves_sha256=row['curves_sha256'],
            curves_top_level=list(curve) if isinstance(curve,dict) else 'list'))
    out = dict(status='ROOT_READ_HARD_AFFINE_HISTORY_STOP_DUPLICATE_GRAPH',
        time=datetime.now(timezone.utc).isoformat(),audit_sha256=sha(AUDIT),
        root_personally_read_full_frozen_honest_affine_forest_and_hard_affine_tree=True,
        historical_completed_jobs=len(jobs), jobs=jobs, source_bindings=verified,
        decision='Do not implement ordinary Cubist/model-tree under a new name.',
        distinction='Discrete child-optimal affine LAD split/pruning was not established in this bounded audit; surrogate loss was not identified as the failure cause, so this absence alone does not qualify a new training.',
        scope='Historical source and actual completed aggregate results/curves. No real array/model/prediction load. No new formal job or numeric policy reward.',
        model_family_failure_not_universal=True, official_scores_not_used=True)
    (ROOT/'reviews/HARD_MODEL_TREE_HISTORY_ROOT_REVIEW.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n','utf-8')
    plan_path=ROOT/'RESEARCH_PLAN.json'
    plan=json.loads(plan_path.read_text('utf-8'))
    plan['latest_causal_followup']=dict(status='B16_STOP_HARD_TREE_DUPLICATE_STOP_CONSTRUCTIVE_POLYNOMIAL_SOURCE_AUDIT',
        next_directory='line_mechanism/constructive_polynomial',stage='source_history_audit_only',
        reason='Dense independent fit/inner gap motivates testing whether a genuinely untried fit-internal topology-regularity learner exists. GMDH acronym or polynomial naming alone establishes no novelty.',
        new_training_authorized=False,new_candidate=False)
    plan['hard_model_tree_feedback']=out['decision']+' '+out['distinction']
    plan_path.write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n','utf-8')
    p=ROOT/'SUPERVISOR.txt'
    line=f"{out['time']} 最新覆盖：hard model-tree两冻结真实source+13 completed结果/曲线绑定已root读；监督hard分区/raw affine physicalLAD叶和STE共同学习都已实际完成，普通Cubist改名STOP。B16总102正式job全审阅、没有候选。parent_tangent_coverage正在constructive_polynomial仅source/completed历史审计：递归二元多项式单元、fit内部regularity构造拓扑是否真正不同于旧cascade/CP/symbolic，未证不同不得实现；无新的model/data load/worker/freeze。所有旧边界及11:00不新开训练继续有效。\n"
    p.write_text(line+p.read_text('utf-8'),'utf-8')
    print(json.dumps(dict(status=out['status'],verified_completed_jobs=len(jobs)),ensure_ascii=False))

if __name__=='__main__':
    main()
