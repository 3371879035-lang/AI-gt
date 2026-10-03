"""Root-approved raw-retention source gate; no numerical data load."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json,difflib
ROOT=Path(__file__).resolve().parent
P=ROOT/'line_mechanism/constructive_polynomial';D=P/'raw_retention'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    b=json.loads((D/'SOURCE_BINDINGS.json').read_text('utf-8'))
    for n,h in b['files'].items():assert sha(D/n)==h,n
    for n,h in json.loads((D/'PARENT_BINDINGS.json').read_text('utf-8')).items():assert sha(n)==h,n
    t=json.loads((D/'TEST_REPORT.json').read_text('utf-8'))
    assert t['status']=='PASS' and len(t['tests'])==13 and b['executable_contracts']==11
    r=json.loads((D/'review/INDEPENDENT_SOURCE_REVIEW.json').read_text('utf-8'))
    assert not r['confirmed_scientific_blockers']
    old=(P/'recursion_boundary/gmdh_model.py').read_text('utf-8')
    new=(D/'gmdh_model.py').read_text('utf-8')
    assert new==old.replace("pool=[q[1] for q in retained]","pool=sorted(set([f'x{i}' for i in range(f.shape[1])]+[q[1] for q in retained]))")
    helper=(P/'actual_engineering.py').read_text('utf-8').replace('ROOT=HERE.parents[1]','ROOT=HERE.parents[2]').replace('reviews/CONSTRUCTIVE_POLYNOMIAL_SOURCE_ROOT_REVIEW.json','reviews/POLYNOMIAL_RAW_RETENTION_SOURCE_ROOT_REVIEW.json')
    (D/'actual_engineering.py').write_text(helper,'utf-8')
    gate=dict(status='ROOT_READ_FIXED_SOURCE_SYNTHETIC_APPROVED_ONCE_BOUNDED_ACTUAL',
        time=datetime.now(timezone.utc).isoformat(),module='gmdh_model.py',module_sha256=sha(D/'gmdh_model.py'),
        worker_sha256=sha(ROOT/'worker_template.py'),helper_sha256=sha(D/'actual_engineering.py'),
        source_bindings_sha256=sha(D/'SOURCE_BINDINGS.json'),test_report_sha256=sha(D/'TEST_REPORT.json'),
        independent_sha256=sha(D/'review/INDEPENDENT_SOURCE_REVIEW.json'),
        root_personally_read_full_main_tests_readme_helper_and_independent_review=True,
        parent_actual_review_sha256=sha(ROOT/'reviews/POLYNOMIAL_RECURSION_ACTUAL_ROOT_REVIEW.json'),
        scientific_change='Raw IDs remain eligible beside retained preceding layer units; only pool differs. Width8/layers4/ridge/split/progress/global serving identical.',
        limitations=['Candidate opportunities and capacity co-vary.','Synthetic new test proves operand access, not restored-field coefficient contribution.','Generic raw skip already implemented historically.'],
        contract_count=11,observation_rows=2,formal_freeze_authorized=False,new_candidate=False,
        bounds='One preimport resource gate; original dev0 learning_calls; only tr labels decoded; outerNaN and no scoring; both arms same/fresh cold parity.')
    (ROOT/'reviews/POLYNOMIAL_RAW_RETENTION_SOURCE_ROOT_REVIEW.json').write_text(json.dumps(gate,indent=2,ensure_ascii=False)+'\n','utf-8')
    print(json.dumps(dict(status=gate['status'],source=gate['module_sha256'])))
if __name__=='__main__':main()
