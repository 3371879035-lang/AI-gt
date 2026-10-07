"""Root source/synthetic review and bounded real engineering authorization."""
from pathlib import Path
from datetime import datetime, timezone
import ast, hashlib, json

ROOT=Path(__file__).resolve().parent
D=ROOT/'line_parent_audit/tangent_audit/implementation'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads(Path(p).read_text('utf-8-sig'))
def save(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n','utf-8')

def main():
    report=read(D/'ENGINEERING_REPORT.json')
    assert report['status']=='SOURCE_AND_SYNTHETIC_CONTRACTS_COMPLETE_NO_REAL_RUN'
    assert report['tests']['tests']==12 and report['tests']['failures']==0 and report['tests']['errors']==0
    for n,h in report['source_sha256'].items():assert sha(D/n)==h
    original=ast.parse((ROOT/'line_parent_audit/full19/full19_decoder.py').read_text('utf-8-sig'))
    copied=ast.parse((D/'stage_binding.py').read_text('utf-8-sig'))
    for n in ('sha','ih','module','Baseline','load_stage'):
        a=next(x for x in original.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name==n)
        b=next(x for x in copied.body if isinstance(x,(ast.FunctionDef,ast.ClassDef)) and x.name==n)
        assert ast.dump(a)==ast.dump(b)
    binding=read(D/'SOURCE_BINDINGS.json')
    assert sha(binding['original_source'])==binding['original_source_sha256']
    assert sha(binding['bindings_path'])==binding['bindings_sha256']
    obj=dict(time=datetime.now(timezone.utc).isoformat(),
        status='ROOT_PERSONALLY_READ_SOURCE_SYNTHETIC_APPROVED_BOUNDED_ACTUAL_ENGINEERING_ONLY',
        source_files=report['source_sha256'],synthetic_tests=12,
        loader_AST_identical=True,synthetic_solver_independent_exact_test=True,
        root_personally_read=['parent_tangent.py','lad_map.py','stage_binding.py','test_contracts.py','README.md','ENGINEERING_REPORT.json','worker_template.py','freeze_batch.py'],
        source_findings=[
            'Exact functional_call+jvp original median physical path, eval modules, backbone or original median-head scope only; unchanged parameter values.',
            'Stable geometry/member-ID sign sketch, canonical accumulation, original baseline and role coefficients; no full Jacobian or hidden alignment.',
            'ADMM signs consistent with A beta+z=r; separate primal/dual and two stationarity blocks; uncertified solve is invalid evidence.',
            'Current-fit RMS and residual mean normalize both arms. Query labels are accessed only after solution/features, and only to select zero versus converged solution.',
            'Refit chosen zero skips solver/JVP; chosen one rebuilds stage-specific parent/RMS/mean and same fixed solve.',
            'Serialization retains original sources/checkpoints/binding, but baseline has explicit canonical runtime dependencies. Synthetic cold load uses patched baseline and is not actual runtime proof.'],
        bounded_real_authorization=dict(
            process_count=1,threads=1,minimum_preimport_RAM_GiB=5.9,
            CPU_reserve_logical=2,foreign_processes_untouched=True,
            first='dev0 lawful selection parent anchor check and body/head32-direction JVP benchmark on first64 fit X rows; query labels not read',
            if_compatible='original worker learning_calls for full dev0 body/head selection-to-refit, zero-versus-one solution only, no outer-target evaluation',
            cold_load='same process and independent fresh Python from actual selected model; additionally one fit-only stage1 if both chosezero',
            failures='preserve actual runtime errors/certificates; no scientific loss/rank/seed/teacher workaround without separate root review'),
        formal_freeze_authorized=False,formal_training_started=False,new_candidate=False,
        real_worker_reports_pending=True,independent_source_review_pending=True,
        official_scores_used=False, no_honest_OOF_or_fresh_holdout=True,
        expected_signal='unknown',prior_generic_NTK_already_completed=True)
    save(ROOT/'reviews/PARENT_TANGENT_SOURCE_ROOT_REVIEW.json',obj)
    plan=read(ROOT/'RESEARCH_PLAN.json')
    plan['current_structural_depth']='98 completed formal jobs root reviewed. B15 recipe retired, old oblivious-tree STOP. Strong complete19 backbone/head tangent source and12 synthetic contracts root-reviewed; one bounded actual compatibility benchmark then lawful dev0 worker selection/refit/cold-load authorized, not formal frozen training or a candidate.'
    plan['latest_causal_followup'].update(status='ROOT_APPROVED_BOUNDED_PARENT_TANGENT_ACTUAL_ENGINEERING_PENDING',
        root_source_review='reviews/PARENT_TANGENT_SOURCE_ROOT_REVIEW.json',
        real_model_or_data_load_authorized=True,formal_freeze_authorized=False,
        synthetic_tests_passed=12,actual_benchmark='pending',actual_worker='pending',actual_cold_load='pending')
    save(ROOT/'RESEARCH_PLAN.json',plan)
    s=ROOT/'SUPERVISOR.txt';lines=s.read_text('utf-8').splitlines()
    lines.insert(1,datetime.now(timezone.utc).isoformat()+'最新tangent覆盖：98 formal已审阅/no候选。Root亲读parent_tangent/lad_map/stage_binding/12tests及worker接口并核最终7文件hash与loader AST；已批准parent_tangent_coverage一次真实dev0 selection fit64行两arm32方向/19member JVP兼容耗时基准，成功才full实际worker.learning_calls内部selection→refit/独立coldload，不读outery；若全选0另做fit-only stage1冷加载。source主要8989c3036f8f1d41222e846a929a5af9be17e5d57594befc507c105c67836173，报告reviews/PARENT_TANGENT_SOURCE_ROOT_REVIEW.json。现在工程真实结果待定，无formal freeze，不把synthetic当收益；新parent_tangent_source_review独立只读正在进行。资源gate5.9GB/2核，其他AI不动，不重复唤醒工作中代理。')
    s.write_text('\n'.join(lines)+'\n','utf-8')
    print(json.dumps(dict(status=obj['status'],formal_jobs=98,new_candidate=False),ensure_ascii=False))

if __name__=='__main__':main()
