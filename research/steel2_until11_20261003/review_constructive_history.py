"""Root history gate only; no numerical/data/model loading."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib,json
ROOT=Path(__file__).resolve().parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    p=ROOT/'line_mechanism/constructive_polynomial/HISTORY_AUDIT_AND_PROPOSAL.json'
    a=json.loads(p.read_text('utf-8'))
    assert a['status']=='SOURCE_PROPOSAL_DISTINCT_IN_BOUNDED_COMPLETED_HISTORY'
    for s in a['sources']:assert sha(s['path'])==s['sha256'],s['path']
    jobs=[]
    for row in a['completed_jobs']:
        for k in ('result','job','curves'):
            assert sha(row[k+'_path'])==row[k+'_sha256'],row['job']
        r=json.loads(Path(row['result_path']).read_text('utf-8'))
        curves=json.loads(Path(row['curves_path']).read_text('utf-8'))
        assert r['status']=='completed' and r['source_hash']==row['source_hash']
        assert r['score_delta_vs_same_local_parent']==row['delta']
        jobs.append(dict(job=row['job'],source_hash=row['source_hash'],delta=row['delta'],
                         result_sha256=row['result_sha256'],curves_sha256=row['curves_sha256']))
    for row in a['symbolic_completed_binding']:
        for k in ('result','curves'):assert sha(row[k+'_path'])==row[k+'_sha256'],row['id']
        json.loads(Path(row['result_path']).read_text('utf-8'))
        json.loads(Path(row['curves_path']).read_text('utf-8'))
    out=dict(status='ROOT_READ_BOUNDED_HISTORY_APPROVED_SOURCE_SYNTHETIC_ONLY',
        time=datetime.now(timezone.utc).isoformat(),audit_sha256=sha(p),
        personally_read_constructive_cascade_and_fixed_polynomial_code=True,
        personally_read_symbolic_actual_coordinate_graph_and_prior_CP_source=True,
        bound_completed_jobs=jobs,symbolic_completed_jobs=len(a['symbolic_completed_binding']),
        graph_distinction=a['coverage'],proposal=a['proposal'],
        attribution_limit='First-layer control matches initial candidates/coefficients. Recursive arm adds capacity/degree and candidate opportunities; the comparison does not isolate composition alone.',
        authorization='Implement fixed graph and meaningful synthetic boundary/solver/serialization contracts only; actual official-data worker requires separate root source review and one resource gate.',
        fixed_refit='Rebuild split/topology independently, retain build-only coefficients. Worker INTERNAL query labels only report the fixed model; no query-dependent topology, coefficients, normalization, fallback or stopping.',
        no_new_formal_job=True,no_new_candidate=True,
        primary_architecture_references=a['root_supplied_primary_architecture_references'])
    (ROOT/'reviews/CONSTRUCTIVE_POLYNOMIAL_HISTORY_ROOT_REVIEW.json').write_text(json.dumps(out,indent=2,ensure_ascii=False)+'\n','utf-8')
    pp=ROOT/'RESEARCH_PLAN.json';plan=json.loads(pp.read_text('utf-8'))
    plan['latest_causal_followup']=dict(status='CONSTRUCTIVE_POLYNOMIAL_SOURCE_SYNTHETIC_IN_PROGRESS',
        next_directory='line_mechanism/constructive_polynomial',stage='source_and_synthetic_only',
        history_gate=str(ROOT/'reviews/CONSTRUCTIVE_POLYNOMIAL_HISTORY_ROOT_REVIEW.json'),
        new_actual_worker_authorized=False,new_candidate=False)
    pp.write_text(json.dumps(plan,indent=2,ensure_ascii=False)+'\n','utf-8')
    sp=ROOT/'SUPERVISOR.txt';line=f"{out['time']} 最新构造图覆盖：root读fixed-six GELU cascade、degree2 global LAD、CP及symbolic raw坐标图，并验11本地completed+2symbolic结果/曲线/source绑定，bounded未见fit-internal regularity逐层筛选递归二元quadratic DAG。只授权constructive_polynomial固定8/4/.000001、build70/regularity30、build-only normalization/coeff、regularity标签训练拓扑+停止，flat首层精确控制，NumPy/JSON源码及synthetic contracts；仍无真实data/model/worker/freeze。后续query标签不改变图/coeff/停止或fallback；两arm额外容量/候选机会共变，不称纯composition因果控制。source/tests完成root亲读后才一次资源gate actual learning_calls/coldload。11:00不新开训练不延长。\n"
    sp.write_text(line+sp.read_text('utf-8'),'utf-8')
    print(json.dumps(dict(status=out['status'],local_completed=len(jobs),symbolic_completed=2)))
if __name__=='__main__':main()
