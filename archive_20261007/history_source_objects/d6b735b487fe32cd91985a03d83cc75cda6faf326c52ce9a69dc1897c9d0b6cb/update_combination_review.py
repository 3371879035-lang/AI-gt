from pathlib import Path
import hashlib
import json

root = Path(__file__).resolve().parent
report_path = root / 'COMBINATION_REVIEW.json'
probe = root.parent / 'gpu_concept_probe'
report = json.loads(report_path.read_text(encoding='utf-8'))
receipt = json.loads((probe / 'ENGINEERING_CPU.json').read_text(encoding='utf-8'))
hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (probe / 'source').glob('*.py')}
assert all(hashes[k] == v for k, v in receipt['source_sha256'].items())
assert receipt['all_pass'] and receipt['scope'] == 'synthetic_cpu_only'
report['reviewed_revision_history'] = [{
    'prior_source_hashes': report['source_hashes'],
    'repair': 'The author removed initial_theta zeroing for exactly FIT-constant concepts before freeze, retained residual-only masking, and added an explicit constant-on-FIT/variable-query analytic fixture.',
    'original_materials_preserved_at': str(probe / 'pre_freeze_constant_fix'),
    'reviewer_execution': 'No candidate source or tests executed by reviewer. Source change read; authored receipt read and every receipt source hash independently matched to current files.'
}]
report['source_hashes'] = hashes
report['status'] = 'STATIC_AND_CPU_RECEIPT_REVIEWED_GPU_AND_ACTUAL_ROLE_GATES_PENDING'
findings = {x['id']: x for x in report['findings']}
f = findings['MATH_INIT']
f['fact'] = f['fact'].replace('subject to the constant-concept caveat.', 'with the constant-concept initialization defect corrected before freeze.')
f = findings['CLIPPING_AND_CONSTANT_CONCEPTS']
f['fact'] = 'The native analytic decoder is unclipped; ConceptModel clamps log(pred/FITmean) to [-6,6]. A pre-freeze repair now retains analytic initial coefficients for exactly FIT-constant concepts; only their learnable residual coefficient is masked.'
f['risk'] = 'Global initial-function exactness still does not follow outside the clamp domain. The prior constant-concept query-parity defect is closed in the reviewed revised algebra and an explicit synthetic fixture.'
f['required_runtime_gate'] = 'Assert or measure zero clipping on every actual step0 evaluation set and record later clipping; check native/model parity on actual FIT and label-free query.'
f['repair_receipt'] = {'constant_query_max_abs': receipt['checks']['FIT_constant_query_variable_analytic_coefficient']['max_abs'], 'author_test_scope': 'synthetic CPU only'}
f = findings['TRUE_STATE_RECOVERY']
f['severity'] = 'pass_static_and_CPU_receipt_GPU_pending'
f['runtime_pending'] = 'The CPU synthetic receipt reports eight checks passed, including same-init rows and fresh-process nonzero-Adam step2-to3 exact restore. Reviewer independently matched all receipt source hashes but did not execute the tests. Actual GPU/device restoration and actual FIT role gates remain pending.'
report['CPU_receipt_review'] = {
    'path': str(probe / 'ENGINEERING_CPU.json'),
    'sha256': hashlib.sha256((probe / 'ENGINEERING_CPU.json').read_bytes()).hexdigest(),
    'source_hashes_independently_match': True,
    'checks': len(receipt['checks']),
    'all_pass': receipt['all_pass'],
    'scope': receipt['scope'],
    'official_data_opened': receipt['official_data_opened'],
    'science_updates': receipt['science_updates'],
    'engineering_updates': receipt['engineering_updates'],
    'initial_parity_max_abs': receipt['checks']['initial_function_and_C_vs_J']['max_abs'],
    'initial_clip_fraction': receipt['checks']['initial_function_and_C_vs_J']['initial_clip_fraction'],
    'initial_C_risk': receipt['checks']['initial_function_and_C_vs_J']['R_C'],
    'initial_J_risk': receipt['checks']['initial_function_and_C_vs_J']['R_J'],
    'parameter_count': receipt['checks']['initial_function_and_C_vs_J']['parameter_count'],
    'reviewer_reran_tests': False
}
report['admission_pending'].remove('Completed primitive receipt with reviewed source binding')
report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'path': str(report_path), 'sha256': hashlib.sha256(report_path.read_bytes()).hexdigest(), 'status': report['status']}, ensure_ascii=False))
