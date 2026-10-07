"""Root-gate recursion child and prepare a separately bound actual helper."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
ROOT=Path(__file__).resolve().parent
P=ROOT/'line_mechanism/constructive_polynomial';D=P/'recursion_boundary'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    b=json.loads((D/'SOURCE_BINDINGS.json').read_text('utf-8'))
    for n,h in b['files'].items():assert sha(D/n)==h,n
    pb=json.loads((D/'PARENT_BINDINGS.json').read_text('utf-8'))
    for n,h in pb.items():assert sha(P/n)==h,n
    tests=json.loads((D/'TEST_REPORT.json').read_text('utf-8'))
    assert tests['status']=='PASS' and len(tests['tests'])==11
    assert b['executed_contracts']==10 and all(t['status']=='PASS' for t in tests['tests'])
    independent=json.loads((D/'review/INDEPENDENT_SOURCE_REVIEW.json').read_text('utf-8'))
    text=(P/'actual_engineering.py').read_text('utf-8')
    assert 'ROOT=HERE.parents[1]' in text and "reviews/CONSTRUCTIVE_POLYNOMIAL_SOURCE_ROOT_REVIEW.json" in text
    text=text.replace('ROOT=HERE.parents[1]','ROOT=HERE.parents[2]').replace(
        'reviews/CONSTRUCTIVE_POLYNOMIAL_SOURCE_ROOT_REVIEW.json',
        'reviews/POLYNOMIAL_RECURSION_SOURCE_ROOT_REVIEW.json')
    (D/'actual_engineering.py').write_text(text,'utf-8')
    gate=dict(status='ROOT_READ_FIXED_SOURCE_SYNTHETIC_APPROVED_ONCE_BOUNDED_ACTUAL',
        time=datetime.now(timezone.utc).isoformat(),module='gmdh_model.py',module_sha256=sha(D/'gmdh_model.py'),
        worker_sha256=sha(ROOT/'worker_template.py'),helper_sha256=sha(D/'actual_engineering.py'),
        test_report_sha256=sha(D/'TEST_REPORT.json'),independent_sha256=sha(D/'review/INDEPENDENT_SOURCE_REVIEW.json'),
        root_personally_read_exact_source_diff_tests_readme_and_parent_bindings=True,
        actual_parent_review_sha256=sha(ROOT/'reviews/POLYNOMIAL_ACTUAL_V1_ROOT_REVIEW.json'),
        scientific_change='Expansion progress against previous polynomial layer, separately from global served minimum; unchanged8/4/ridge/split/solver/features.',
        bounds='One preimport resource gate, dev0 original learning_calls selection/refit, outerNaN no scoring, same/fresh coldload botharms, exactfirstlayer control.',
        contract_count=10,observation_rows=1,formal_freeze_authorized=False,new_candidate=False)
    (ROOT/'reviews/POLYNOMIAL_RECURSION_SOURCE_ROOT_REVIEW.json').write_text(json.dumps(gate,indent=2,ensure_ascii=False)+'\n','utf-8')
    print(json.dumps(dict(status=gate['status'],source=gate['module_sha256'])))
if __name__=='__main__':main()
