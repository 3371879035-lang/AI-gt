"""Root-read model-authored cascade: one finite first actual pair only."""
from pathlib import Path
import ast,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'reviews'))
from runner import read,put,sha,now
from approve_recovery_and_local_rfm import start
if __name__=='__main__':
    S=ROOT/'model_dream/after_local_rfm_feedback';H=S/'actual_engineering/run.py'
    assert sha(S/'main.py')=='24682700951e7999f0073bad4ec805e9324d340afdf272d38454682e8058296e'
    assert sha(H)=='35a98d96282950b9f6aa0fa61f9e1bbd1d3cae3b9511853fc51152d5a9bf5b24'
    plan=read(S/'PROPOSAL.json');assert all(sha(ROOT/n)==h for n,h in plan['input_bindings'].items())
    history=read(S/'HISTORY_BINDINGS.json');checks=[]
    for entry in history['recent']:
        p=Path(entry['path']) if 'path' in entry else ROOT/'reviews'/entry['review']
        assert sha(p)==entry['sha256'];checks.append(dict(path=str(p),sha256=sha(p)))
    OLD=ROOT.parent/'20261002_until22'
    for item in history['closest_completed_forest_jobs']:
        result=OLD/'results'/(item['job']+'.json');r=read(result)
        assert r['status']=='completed' and sha(result)==item['result_sha256']
        curve=Path(r['curves_path']);assert sha(curve)==item['curves_sha256']
        source=OLD/'snapshots'/r['source_hash'][:20]
        assert all(sha(source/n)==h for n,h in item['source_files'].items())
        c=read(curve)
        assert all(len(c[n])==v for n,v in item['all_curve_rows'].items())
        checks.append(dict(job=item['job'],source_hash=r['source_hash'],result_sha256=sha(result),curves_sha256=sha(curve),outer_delta=r['score_delta_vs_same_local_parent']))
    synthetic=read(S/'SYNTHETIC_REPORT.json');assert synthetic['status']=='SYNTHETIC_ONLY_PASS'
    files=['main.py','test_synthetic.py','MODEL_DECISION.md','PROPOSAL.json','SYNTHETIC_REPORT.json','HISTORY_BINDINGS.json','PRIMARY_SOURCE_RECEIPT.json','actual_engineering/run.py']
    for n in files:
        if n.endswith('.py'):ast.parse((S/n).read_text('utf-8'))
    gate=ROOT/'reviews/FOREST_CASCADE_SOURCE_ROOT_REVIEW.json'
    put(gate,dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),engineering_helper_sha256=sha(H),proposal_sha256=sha(S/'PROPOSAL.json'),source_files={n:sha(S/n) for n in files},root_read_complete_source_test_decision_protocol_and_helper_diff=True,history_bindings_checked=checks,actual_training_authorized=True,formal_training_authorized=False,maximum_fits=4,maximum_layers=12,maximum_tree_fits=1536,outer_scored=False,candidate=False,benefit_established=False,scientific_risks=['Jointtarget absolute split criterion and nativeforestmean versus selected physicalTimeMAE','Direct tree OOB not wholepipeline honest OOF; indirect upstream label paths declared','TrainOOB versus servealltrees featurevariance gap','All devreused; unknown gain permitted for bounded causalmechanism pilot'],external_data_weights_used=False,full_author_reproduction=False))
    print(start('forest_cascade',H,gate,H.parent/'START.json'))
