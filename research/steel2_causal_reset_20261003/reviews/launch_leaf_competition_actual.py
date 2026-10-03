"""Root gate for one author-inspired finite hard-tree competition pair."""
from pathlib import Path
import ast,sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'reviews'))
from runner import read,put,sha,now
from approve_recovery_and_local_rfm import start
if __name__=='__main__':
    S=ROOT/'model_dream/after_hodge_feedback';H=S/'actual_engineering/SOURCE/launch.py'
    assert sha(S/'leaf_competition.py')=='fda49ff5826ae34edf17c0573ee4f3f9853fab410e55dcaa52eb6d938f6206ae'
    assert sha(S/'PROPOSAL.json')=='bab083d21eccb7c3121ba199351da609028f7813bed90d259df8f0410f9ea162'
    manifest=read(S/'SOURCE_MANIFEST.json');assert all(sha(S/n)==h for n,h in manifest['files'].items())
    history=read(S/'HISTORY_BINDINGS.json');count=0
    for name in ('reviews','nearest_frozen_sources','prior_tree_root_reviews','hodge_private_records'):
        for row in history[name]:assert sha(Path(row['path']))==row['sha256'];count+=1
    independent=read(ROOT/'reviews/LEAF_COMPETITION_INDEPENDENT_SOURCE_REVIEW.json')
    assert not independent['blockers']
    assert all(sha(S/n)==h for n,h in independent['inspected_sha256'].items())
    for name in ('SYNTHETIC_REPORT.json','NUMERIC_REPORT.json'):
        r=read(S/name);assert r['status']=='PASS' and r['synthetic_only']
    assert read(S/'SYNTHETIC_REPORT.json')['count']==33 and read(S/'NUMERIC_REPORT.json')['count']==4
    common=ast.parse((S/'actual_engineering/SOURCE/common.py').read_text('utf8'))
    inputs=next(ast.literal_eval(n.value) for n in common.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='INPUTS' for t in n.targets))
    assert all(sha(ROOT/n)==h for n,h in inputs.items())
    files=['leaf_competition.py','synthetic_contracts.py','numeric_contracts.py','MODEL_DECISION.md','PROPOSAL.json','HISTORY_BINDINGS.json','SYNTHETIC_REPORT.json','NUMERIC_REPORT.json']
    helpers=['SOURCE/common.py','SOURCE/worker.py','SOURCE/launch.py']
    for p in [S/n for n in files if n.endswith('.py')]+[S/'actual_engineering'/n for n in helpers]:ast.parse(p.read_text('utf8'))
    gate=ROOT/'reviews/LEAF_COMPETITION_SOURCE_ROOT_REVIEW.json'
    put(gate,dict(status='ROOT_SOURCE_APPROVED_FOR_ONE_PAIRED_INTERNAL_ENGINEERING',time=now(),source_files={n:sha(S/n) for n in files},actual_engineering_source_files={n:sha(S/'actual_engineering'/n) for n in helpers},engineering_helper_sha256=sha(H),proposal_sha256=sha(S/'PROPOSAL.json'),independent_review_sha256=sha(ROOT/'reviews/LEAF_COMPETITION_INDEPENDENT_SOURCE_REVIEW.json'),history_paths_hash_checked=count,root_read_complete_main_tests_numeric_protocol_decision_helpers=True,root_previously_read_pinned_selective_adapter_original_learning_calls=True,maximum_fits=4,maximum_epochs=800,outer_scored=False,formal_training_authorized=False,actual_training_authorized=True,candidate=False,benefit_established=False,gradient_claim='True FD continuous leaf values/weights only; biased hard split STE separately independently compared surrogateVJP',control='Same initial parameter graph and optimizer; zero logit uniform control, treatment adds active leafweight capacity disclosed',scientific_risks=['Random cold fullTime may remain weak','Leaf competition collapse/starvation/overfit','Biased hard routing surrogate','All devreused; finite unknown mechanism allowed'],external_data_weights_used=False,full_author_reproduction=False))
    print(start('leaf_competition',H,gate,S/'actual_engineering/LAUNCH_STARTED.json'))
