"""Root-read fixed source and synthetic evidence before one actual worker smoke."""
from pathlib import Path
from datetime import datetime,timezone
import hashlib,json
ROOT=Path(__file__).resolve().parent
HERE=ROOT/'line_mechanism/constructive_polynomial'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    b=json.loads((HERE/'SOURCE_BINDINGS.json').read_text('utf-8'))
    for n,h in b['files'].items():assert sha(HERE/n)==h,n
    t=json.loads((HERE/'TEST_REPORT.json').read_text('utf-8'))
    assert t['status']=='PASS' and len(t['tests'])==9 and all(q['status']=='PASS' for q in t['tests'])
    ind=json.loads((HERE/'review/INDEPENDENT_SOURCE_REVIEW.json').read_text('utf-8'))
    helper=(HERE/'actual_engineering.py').read_text('utf-8')
    assert 'm.Model.load' in helper and 'm.PolynomialModel.load' not in helper
    r=dict(status='ROOT_READ_FIXED_SOURCE_SYNTHETIC_APPROVED_ONCE_BOUNDED_ACTUAL',
        time=datetime.now(timezone.utc).isoformat(),module='gmdh_model.py',module_sha256=sha(HERE/'gmdh_model.py'),
        worker_sha256=sha(ROOT/'worker_template.py'),helper_sha256=sha(HERE/'actual_engineering.py'),
        test_report_sha256=sha(HERE/'TEST_REPORT.json'),source_binding_sha256=sha(HERE/'SOURCE_BINDINGS.json'),
        independent_source_review_sha256=sha(HERE/'review/INDEPENDENT_SOURCE_REVIEW.json'),
        root_personally_read_complete_main_tests_bindings_readme_and_helper=True,
        fixed_recipe=dict(width=8,layers=4,ridge=1e-6,build_fraction=.7,stop_tolerance=1e-10,
                          stop_tolerance_units='normalized_Time_MAE, not seconds'),
        test_count=9,synthetic_seconds=t['seconds'],synthetic_nonzero_recursive_chosen=t['recursive_chosen'],
        known_repaired_helper_class_name='PolynomialModel to actual Model before first real execution',
        source_not_changed=True,
        scope='Once preimport RAM>=5.9GiB and2core headroom: both arms original dev0 learning_calls selection->refit; decode only tr target values, outer stays NaN; same/fresh process bitwise save/load; no outer score.',
        boundary='Build-only coefficients/vocabulary/scales. Regularity labels adaptively train topology. Refitting rebuilds the same fixed algorithm on a new current-fit split; worker query labels only report fixed-model metric.',
        limitations=['Recursion and effective capacity/candidate opportunities co-vary.',
                    'Square loss coefficient fit differs MAE topology criterion.',
                    'Resource checks via phase callbacks do not continuously monitor every candidate/cold subprocess.',
                    'Synthetic first overflow fixture assertion failed and chronology/resource instruction are preserved; no scientific negative evidence.',
                    'Unknown real-data effect; engineering success never establishes a candidate.'],
        formal_freeze_authorized=False,new_candidate=False)
    (ROOT/'reviews/CONSTRUCTIVE_POLYNOMIAL_SOURCE_ROOT_REVIEW.json').write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n','utf-8')
    print(json.dumps(dict(status=r['status'],source=r['module_sha256'])))
if __name__=='__main__':main()
