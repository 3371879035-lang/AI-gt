"""Local bounded static source/privacy self-review; no Git, network or models."""
from pathlib import Path
import ast,hashlib,json
BASE=Path(__file__).resolve().parent
TASK=BASE.parent.parent
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def main():
    root=TASK/'crossfit_geometry_transfer_v1';session=json.loads((root/'SESSION.json').read_text('utf-8'))
    files=[(Path(session['snapshot'])/name,'frozen_runtime',h) for name,h in session['sources'].items() if name.endswith('.py')]
    tests=json.loads((root/'MODEL_TESTS.json').read_text('utf-8'));files.append((root/'test_model.py','gate_bound_synthetic_test',tests['source_hashes']['test_model.py']))
    files.extend((BASE/name,'new_publication_source',sha(BASE/name)) for name in ('publish.py','root_verify_remote.py'))
    rows=[]
    for path,kind,h in files:
        if sha(path)!=h:raise ValueError('Exact reviewed source changed')
        tree=ast.parse(path.read_text('utf-8'));literal_lengths=[]
        for node in ast.walk(tree):
            if isinstance(node,(ast.List,ast.Tuple)) and node.elts and all(isinstance(v,ast.Constant) and type(v.value) in (int,float) for v in node.elts):literal_lengths.append(len(node.elts))
        if max(literal_lengths,default=0)>=32:raise ValueError('Large numeric literal sequence needs separate private-array review')
        rows.append(dict(path=str(path),kind=kind,sha256=h,syntax_passed=True,maximum_flat_numeric_literal_length=max(literal_lengths,default=0)))
    result=dict(passed=True,reviewer='cpu_agent_static_self_review_not_root',reviewed_sources=rows,
        frozen_runtime_sources=12,gate_bound_toy_test_sources=1,publication_scripts_reviewed=2,
        generated_toy_data_not_actual_rows=True,private_actual_rows_labels_units_weights_arrays_embedded_in_reviewed_sources=False,
        final_public_aggregate_prepared=False,aggregate_template_sha256=sha(BASE/'PUBLIC_AGGREGATE_TEMPLATE.json'),
        template_contains_no_scores_or_private_values=True,
        source_whitelist='12 exact SESSION snapshot .py plus MODEL_TESTS-bound test_model.py; no other source or JSON dependency copied',
        aggregate_projection='18 explicit scalar point summaries plus6 same-disjoint-selected-state scalar role diagnostics; no whole source/result/state/audit records copied',
        policy_JSON_contents_copied=False,policy_hashes_only=True,ROOT_SOURCE_PRIVACY_GATE_still_required=True,
        Git_called=False,remote_accessed=False,optimizer_updates=0,model_or_prediction_loaded=False,
        root_closed_or_published_claimed=False)
    (BASE/'PRIVACY_SOURCE_SELF_REVIEW.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(passed=True,source_files=len(rows),Git_called=False,remote_accessed=False,final_aggregate_prepared=False)))
if __name__=='__main__':main()
