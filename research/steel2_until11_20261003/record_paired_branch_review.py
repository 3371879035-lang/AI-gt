"""Root's source-bound engineering and completed B11 causal review."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib, json
from controller import read, save
from record_completed_reviews import record

ROOT=Path(__file__).resolve().parent
SCOPE=ROOT/'line_parent_audit/honest_information/paired_branch'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    report=read(SCOPE/'PAIRED_CAUSAL_ENGINEERING_REPORT.json')
    for name,h in report['source_hashes'].items():
        assert sha(SCOPE/name)==h,name
    for item in report['history_source_hashes']:
        assert sha(item['path'])==item['sha256']
    assert sha(report['teacher_trace_proof_path'])==report['teacher_trace_proof_sha256']
    assert len(report['smokes'])==6 and all(s['cold_bitwise_equal'] for s in report['smokes'])
    for name,h in report['component_hashes'].items():
        assert sha(SCOPE/name)==h
    results=[]
    for arm in ('PAIR_H0_FrozenW07','PAIR_H1_InFitBranch','PAIR_H2_OOFBranch'):
        for fold in ('dev0','dev1'):
            jid=arm+'_'+fold
            job=read(ROOT/'jobs'/(jid+'.json'))
            result=read(ROOT/'results'/(jid+'.json'))
            assert result['source_hash']==job['source_hash']=='5d9e629736162f45755827a2ee55dd701c7fa7dc82290b62347144d665251225'
            for name,h in job['source_files'].items():
                assert sha(Path(job['source_directory'])/name)==h
            curve=read(result['curves_path'])
            for stage in ('selection','refit'):
                for row in curve[stage]:
                    u=row.get('update')
                    if u:
                        assert u['raw_fit_after']<=u['raw_fit_before']+1e-13
            results.append(dict(job_id=jid,source_hash=result['source_hash'],
                result_sha256=sha(ROOT/'results'/(jid+'.json')),
                curves_sha256=sha(result['curves_path']),
                matched_W07_delta=result['score_delta_vs_same_local_parent'],
                selected_epochs=result['selected_settings']['epochs'],
                inner_first=curve['selection'][0]['inner_Time_MAE'],
                inner_last=curve['selection'][-1]['inner_Time_MAE'],
                selection_teacher_fit_first=curve['selection'][0]['fit_teacher_Time_WMAPE'],
                selection_teacher_fit_last=curve['selection'][-1]['fit_teacher_Time_WMAPE']))
    explanation=('Complete19 semantic log-shift graph differs from old20-contrast scalar PC or constant/spout LAD mixtures; '
        'the paired arms have identical41-dimensional design,798 parameters, common fit-only honest-log scaler and full-fit serving. '
        'Frozen controls exactly recover W07. In-fit both folds internally select epoch0 despite actual fit-risk descent. '
        'OOF selects1 on dev0 with outer matched-parent delta -0.0008086233905 and0 on dev1; later internal risks worsen while teacher-fit risks fall. '
        'Strict row-excluding supervision does not deliver new generalizing signal in this current recipe. Reject without seed/lr/step/penalty sweeps. '
        'Teacher self-inclusion and fitted sample size are jointly changed, and the full-fit serving gap remains; no separate causal attribution. '
        'Fit-contained conditional-signal diagnosis and source-equivalence audit of an exact teacher-world serving intervention are pending, not trained models. '
        'No new candidate or official benefit claim; all development folds were previously reused.')
    record('paired_semantic_boundary_two_fold','semantic_branch_supervision_boundary',
        ['PAIR_H0_FrozenW07','PAIR_H1_InFitBranch','PAIR_H2_OOFBranch'],
        'reject_recipe',explanation,'PAIR_H2_OOFBranch')
    review=dict(time=datetime.now(timezone.utc).isoformat(),read_by='current Codex root',
        status='ENGINEERING_AND_SIX_FORMAL_RESULTS_REVIEWED_REJECT_CURRENT_RECIPE',
        engineering_report_sha256=sha(SCOPE/'PAIRED_CAUSAL_ENGINEERING_REPORT.json'),
        engineering_smokes_independently_cold_bitwise=6,formal_results=results,
        source_history_read=['paired_decoder.py','full19_decoder.py','test_engineering.py','test_integrity.py',
            'old frozen functional_mixture_lad.py','unrolled_target_pc.py physical decode'],
        diagnosis=explanation,reviewed_jobs_total=len(read(ROOT/'reviewed_jobs.json',[])),
        next_steps=['Only current-fit held-out diagnostic of reproducible input-conditioned Time signal, after historical coverage audit',
            'Audit old aligned teacher committee versus explicit new19 per-branch serving graph; if equivalent stop, otherwise test an exact teacher-world serving control before freeze'],
        next_models_formally_trained=False,official_scores_used=False,row_arrays_published=False)
    save(ROOT/'reviews/B11_PAIRED_BRANCH_ROOT_REVIEW.json',review)
    plan=read(ROOT/'RESEARCH_PLAN.json')
    plan['current_structural_depth']='All80 formal jobs through B11 completed and personally reviewed; no new learned matched-parent improvement.'
    plan['B11_feedback']=explanation
    plan['latest_causal_followup']=dict(status='TWO_FIT_ONLY_DIAGNOSTIC_AND_SERVING_GRAPH_AUDITS_IN_PROGRESS',
        formal_training_started=False,review='reviews/B11_PAIRED_BRANCH_ROOT_REVIEW.json',next_steps=review['next_steps'])
    save(ROOT/'RESEARCH_PLAN.json',plan)
    p=ROOT/'SUPERVISOR.txt';text=p.read_text(encoding='utf-8');marker='2026-10-03 04:35最新B11覆盖：'
    if marker not in text:
        lines=text.splitlines(keepends=True)
        lines.insert(1,marker+'80正式job已全完成亲读并审阅。B11三臂两fold快完成：frozen逐位同父；in-fit均选epoch0；OOF dev0选1、分差-0.0008086233905，dev1选0。完整teacher-fit风险持续下降而inner后来上升，严格OOF监督当前配方拒绝，不扫seed/lr/step/penalty。实际source_hash=5d9e629736162f45755827a2ee55dd701c7fa7dc82290b62347144d665251225，798参数/41raw-log维度/真实baseline/19原role系数；工程六独立cold-load通过不是收益。line_mechanism/conditional_signal仅current-fit内诊断可重复输入条件残差信号；full_parent_function_audit在honest_information/teacher_world审计旧aligned committee与同teacher-world19 branch服务图，等价则停止，非等价须因果source/tests/真实worker selection→refit独立cold-load后root读再freeze。两个代理正在工作，别重复唤醒。无新正式训练、暂无候选；所有query标签仍禁入训练，旧部署路径不用于验证。\n')
        p.write_text(''.join(lines),encoding='utf-8')
    print(json.dumps({'reviewed_jobs':review['reviewed_jobs_total'],'current_recipe':'rejected','next_formal_training':False}))

if __name__=='__main__':
    main()
