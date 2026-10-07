"""Root review of actual synthetic contracts; authorize bounded refit forensic."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

ROOT = Path(__file__).resolve().parent
HERE = ROOT / 'line_mechanism/interaction_depth/head_forensic'

def read(p):
    return json.loads(p.read_text('utf-8'))

def save(p, data):
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n', 'utf-8')

def main():
    plan = read(HERE/'SOURCE_PLAN.json')
    for name, expected in plan['tool_source_files'].items():
        if hashlib.sha256((HERE/name).read_bytes()).hexdigest() != expected:
            raise AssertionError('Reviewed source changed: '+name)
    engineering = read(HERE/'ENGINEERING_STATUS.json')
    if engineering['status'] != 'PASS_SYNTHETIC_CONTRACTS' or engineering['tests_passed'] != 8:
        raise AssertionError('Numerical contracts not complete')
    if engineering['real_data_executed'] or not engineering['resource_gate']['passed']:
        raise AssertionError('Unexpected test boundary')
    record = dict(time=datetime.now(timezone.utc).isoformat(),
        status='ROOT_NUMERICAL_CONTRACTS_REVIEWED_BOUNDED_REFIT_FORENSIC_AUTHORIZED',
        root_source_review='reviews/CP_HEAD_FORENSIC_SOURCE_ROOT_REVIEW.json',
        source_hash=plan['tool_source_hash'], tests_passed=8,
        engineering_status_sha256=hashlib.sha256((HERE/'ENGINEERING_STATUS.json').read_bytes()).hexdigest(),
        actual_test_results=engineering,
        scope='Two actually saved E250 refit models and their original fit labels only; fixed old basis, certified physical LAD head diagnostic.',
        runtime_bounds='One pre-import resource gate, one thread, each LP capped at90s. No retry loop, no original artifact mutation.',
        source_mutation_authorized=False, formal_training_authorized=False, new_candidate=False,
        real_data_diagnostic_authorized=True, real_data_diagnostic_executed=False,
        limits='Optimization diagnostics only. This is neither selection-checkpoint reproduction nor honest generalization or organizer approval.')
    save(ROOT/'reviews/CP_HEAD_FORENSIC_NUMERICAL_ROOT_REVIEW.json',record)
    research = read(ROOT/'RESEARCH_PLAN.json')
    research['latest_causal_followup'] = dict(status=record['status'],
        directory='line_mechanism/interaction_depth/head_forensic',
        source_hash=plan['tool_source_hash'], root_source_review=record['root_source_review'],
        root_numerical_review='reviews/CP_HEAD_FORENSIC_NUMERICAL_ROOT_REVIEW.json',
        numerical_tests_passed=True, real_data_diagnostic_authorized=True,
        real_data_diagnostic_executed=False, formal_training_started=False, new_candidate=False)
    research['current_structural_depth'] = '88 formal jobs completed/reviewed, no new candidate. Same-refit E250 CP-head source reviewed, eight synthetic numerical contracts passed. Bounded fixed-basis physical LAD forensic is authorized; actual result is still unknown.'
    save(ROOT/'RESEARCH_PLAN.json', research)
    print(json.dumps(dict(status=record['status'], tests_passed=8, source_hash=plan['tool_source_hash'])))

if __name__ == '__main__':
    main()
