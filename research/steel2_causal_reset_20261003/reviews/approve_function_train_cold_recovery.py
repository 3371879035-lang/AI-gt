"""One independent saved-selected inference check; zero training calls."""
from pathlib import Path
import sys,ast
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'reviews'))
from runner import read,put,sha,now
from approve_recovery_and_local_rfm import start
def main():
    s=ROOT/'model_dream/after_corruption_diagnostic_feedback/cold_evidence_recovery';h=s/'run.py'
    assert sha(h)=='7bcc2f1b3beb321973dd3f7356b25ae33d8d39f6677d55c5bf10efb3ed44f4cf'
    assert sha(s/'PROTOCOL.json')=='4c2d369717f9035dece9758b4256d7e10ca0e114f2e496c0e42073d8cead9ecf'
    assert sha(s/'EVIDENCE_MANIFEST.json')=='9041e4ac07ea70a441180c8afa1c385bc6a0520e117a3e69c265fe4fbdb74a1e'
    ast.parse(h.read_text('utf8'));r=read(s/'AST_ONLY_REPORT.json')
    assert r['status']=='PASS_AST_ONLY_SOURCE_NOT_EXECUTED' and all(r['checks'].values())
    m=read(s/'EVIDENCE_MANIFEST.json')
    assert all(sha(ROOT/n)==v for n,v in m['evidence_sha256'].items())
    assert all(not (ROOT/n).exists() for n in m['unavailable_paths'])
    gate=ROOT/'reviews/FUNCTION_TRAIN_COLD_RECOVERY_ROOT_GATE.json'
    put(gate,dict(status='ROOT_APPROVED_ONE_ZERO_FIT_SELECTED_COLD_RECOVERY',time=now(),helper_sha256=sha(h),
        protocol_sha256=sha(s/'PROTOCOL.json'),evidence_manifest_sha256=sha(s/'EVIDENCE_MANIFEST.json'),
        AST_report_sha256=sha(s/'AST_ONLY_REPORT.json'),root_read_entire_helper_and_protocol=True,
        actual_fits_authorized=0,selected_inference_only=True,original_failed_evidence_preserved=True,
        load_order='Unchanged main preimport5.9 gate before numeric imports; then references cached numpy/torch. Original helper is not modified',
        protocol_legacy_fresh_child_summary='Earlier short fresh_child field is superseded by current protocol.load_order and actual source',
        runtime_reserve_gib=5,preimport_gib=5.9,CPU='Root sampled20/22 measured admission, native1 child; no continuous cap claim',
        paired_complete=False,refit_and_terminal_models_unavailable=True,candidate=False,outer_scored=False))
    return start('function_train_cold_recovery',h,gate,s/'RECOVERY_STARTED.json')
if __name__=='__main__':print(main())
