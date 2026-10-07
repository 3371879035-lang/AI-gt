"""Only stdlib hashes and AST; no execution/import of scientific/helper code."""
import pathlib,json,hashlib,ast
HERE=pathlib.Path(__file__).resolve().parent;ROOT=HERE.parents[1]
SOURCE=ROOT/'model_dream/after_corruption_diagnostic_feedback'
SNAP=SOURCE/'frozen_unstarted_transitions_engineering_8addbbd965b2'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(name,v):(HERE/name).write_text(json.dumps(v,indent=2)+'\n','utf-8')
paths=[SOURCE/'main.py',SNAP/'run.py',SNAP/'PROTOCOL.json',SNAP/'SOURCE_MANIFEST.json',SNAP/'AST_REPORT.json',SNAP/'PRIVATE/transitions/ERROR.json',SNAP/'PRIVATE/transitions/PARTIAL_FIT_STATUS.json']
for tag in ('selected','refit','learned'):
    paths.extend(SNAP/'PRIVATE/transitions'/(tag+suffix) for suffix in ('_model.pt','_COLD_INPUT.npz','_EXPECTED.npy','_FIT_EVIDENCE.json'))
paths.extend(SNAP/'PRIVATE/transitions'/n for n in ('START.json','selection_CURVES.json','refit_CURVES.json'))
write('SOURCE_MANIFEST.json',dict(bound_sha256={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in paths},labels_or_original_dataset_bound=False))
write('PROTOCOL.json',dict(status='SOURCE_ONLY_ROOT_GATE_REQUIRED',scope='one zero-fit target-free forensic of three already saved transitions models',actual_fits_authorized_now=0,proposed_fits=0,proposed_labels=0,allowed_models=['selected','refit','learned'],saved_input_keys=['X','parent'],comparisons=['same_order_vs_saved_expected','reversed_restored_vs_saved_expected_and_same_order','all_rows_singleton_and_batches_7_32_128_256_vs_saved_expected_and_same_order','three_sequential_fresh_processes_vs_saved_expected'],measurement='per target maxAbs, maxRel=abs(delta)/abs(reference), array_equal, dtype-aware bytes bitwise_equal, different_rows; positive finite reference; no tolerance',dtype_evidence='X,parent,expected, transformed Prep array, every network parameter/buffer and torch default dtype captured at actual execution; no dtype inferred as measured before actual',resources=dict(preimport_gib=5.9,runtime_gib=5,logical_cores=22,observed_busy_cap=20,native_threads=1,cpu_sample_seconds=15,continuous_OS_enforcement=False),load_order='unchanged main 5.9GiB preimport gate first, cached numpy/torch after',source_graph_explanation='Prep uses saved numeric imputation/support/categories and saved mean, producing np.float64 packets without query population fitting. Net parameters/buffers/factors explicitly use torch.float64. Factors use einsum, tanh and mask; 22 sequential bmm operations; additive and interaction use matrix-vector reductions. raw_predict splits rows into256. Reversing row order or using singleton/batch sizes changes block membership, shape and memory layout, so floating reduction/kernel rounding can differ. This is a possible mechanism, not established causation before measurement. torch default may be float32 while explicit graph stays float64; actual dtype report is authoritative.',interpretation='No tolerance, pass/fail fix, loss-of-function claim, scientific benefit or negative feedback defined. Quantify first; root interprets after. Original exact assertion remains unchanged.',persistence='new ACTUAL exclusive START/process/error/report/npy files only; original bytes hashed before and after; no delete/retry/model edits',root_gate='reviews/FUNCTION_TRAIN_ROWORDER_FORENSIC_ROOT_GATE.json',root_status='ROOT_APPROVED_ONE_ZERO_FIT_ROWORDER_FORENSIC',required_gate_fields=['helper_sha256','protocol_sha256','manifest_sha256','AST_report_sha256','actual_fits_authorized=0','labels_authorized=0','root_read_entire_helper_and_protocol=true']))
s=(HERE/'run.py').read_text('utf-8');tree=ast.parse(s)
calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call)]
for c in calls:
    if isinstance(c.func,ast.Attribute):
        assert c.func.attr not in ('fit_predict','learning_calls','selective_targets','backward','step','kill','terminate','unlink'),c.func.attr
        if c.func.attr=='save':assert isinstance(c.func.value,ast.Name) and c.func.value.id=='np','Only np.save outputs allowed'
assert "m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)\n    import numpy as np,torch" in s
assert "{'X','parent'}" in s and 'dataset.npz' not in s and 'allclose' not in s
assert "(1,7,32,128,256)" in s
write('AST_REPORT.json',dict(status='STDLIB_AST_SOURCE_CHECK_PASS_UNEXECUTED',helper_sha256=sha(HERE/'run.py'),helper_AST_sha256=hashlib.sha256(ast.dump(tree,include_attributes=False).encode()).hexdigest(),no_fit_teacher_labels_optimizer_model_save_or_process_termination_calls=True,main_before_numeric=True,no_tolerance_or_allclose=True,source_only=True))
print(json.dumps({name:sha(HERE/name) for name in ('run.py','PROTOCOL.json','SOURCE_MANIFEST.json','AST_REPORT.json')},indent=2))
