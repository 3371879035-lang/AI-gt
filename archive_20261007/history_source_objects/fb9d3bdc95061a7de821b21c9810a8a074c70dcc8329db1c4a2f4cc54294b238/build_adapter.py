from pathlib import Path
import json,hashlib,ast
O=Path(__file__).resolve().parent;H=O/'adapter';H.mkdir(exist_ok=True);F=O.parent/'frozen_latent_pool_4625761bb856/adapter';R=O.parents[1]
records=[]
for name in ['main.py','run.py','resource_guard.py','cold_attempts.py','execution_mutex.py','ROOT_GATE.json','EXECUTION_MUTEX_REAL_REPORT.json']:
 p=F/name;raw=p.read_bytes();records.append(dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),read_only=True))
 if name in ['resource_guard.py','cold_attempts.py','execution_mutex.py']:(H/name).write_bytes(raw)
s=(F/'main.py').read_text(encoding='utf-8-sig').replace('frozen aggregation-order graph','cross-moment graph derived from the frozen latent-pool v3 adapter')
s=s.replace("'_aggregation_order_graph'","'_owned_cross_moment_graph'").replace("arm='pool_then_decode'","arm='masked_cross_moment'").replace("('decode_then_pool','pool_then_decode')","('masked_cross_moment','active_cross_moment')").replace('g.AggregationOrderNet','g.CrossMomentNet').replace("['arm']=='pool_then_decode'","['arm']=='active_cross_moment'")
s=s.replace("if free()<5:raise MemoryError('Runtime reserve5GiB')","if free()<5:raise MemoryError('Runtime reserve5GiB')\n    h=pathlib.Path(__file__).resolve().parent\n    if (h/'STOP').exists() or (h.parent.parents[1]/'STOP').exists():raise RuntimeError('Owned STOP')")
# Config semantics are validated before constructing a deserialized network.
s=s.replace('def digest(net):', '''def validated_config(config):
    if set(config)!=set(DEFAULTS):raise ValueError('Exact serialized configuration fields required')
    c={**DEFAULTS,**config}
    if c['arm'] not in ('masked_cross_moment','active_cross_moment'):raise ValueError('Arm')
    if any(c[k]!=DEFAULTS[k] for k in DEFAULTS if k!='arm'):raise ValueError('Frozen recipe changed')
    return c

def branch_parameters(net,branch):
    value=getattr(net,branch)
    return (value,) if isinstance(value,nn_parameter_type()) else value.parameters()
def nn_parameter_type():return torch.nn.Parameter

def digest(net):''')
s=s.replace("prep=Prep.__new__(Prep);prep.__dict__.update(v['prep']);net=", "c=validated_config(v['config'])\n        if not 0<=int(v['epoch'])<=180:raise ValueError('Cold epoch cap')\n        prep=Prep.__new__(Prep);prep.__dict__.update(v['prep']);net=")
s=s.replace("c={**DEFAULTS,**config}\n    if c['arm'] not in ('masked_cross_moment','active_cross_moment'):raise ValueError('Arm')\n    if any(c[k]!=DEFAULTS[k] for k in DEFAULTS if k!='arm'):raise ValueError('Frozen recipe changed')\n    if int(seed)","c=validated_config({**DEFAULTS,**config})\n    if set(config)-set(DEFAULTS):raise ValueError('Unknown recipe fields')\n    if int(seed)")
s=s.replace("('encoder','key','label','transfer','decoder')","('encoder','key','label','transfer','decoder','cross_gate')")
s=s.replace('getattr(net,branch).parameters()','branch_parameters(net,branch)')
s=s.replace('old_order=terminal.net.pool_before_decode;terminal.net.pool_before_decode=not old_order','old_order=terminal.net.cross_moment_active;terminal.net.cross_moment_active=not old_order').replace('terminal.net.pool_before_decode=old_order','terminal.net.cross_moment_active=old_order').replace('terminal_shared_parameter_aggregation_order_gap_min','terminal_fixed_parameter_cross_moment_toggle_gap_min')
s=s.replace("selected_terminal_parameter_distance=nonzero))","selected_terminal_parameter_distance=nonzero,gate_tanh_selected=model.net.cross_gate.detach().tanh().tolist(),gate_tanh_terminal=terminal.net.cross_gate.detach().tanh().tolist(),gate_active=c['arm']=='active_cross_moment',stored_gate_coefficients=48,control_gate_gradient_blocked=c['arm']=='masked_cross_moment'))")
ast.parse(s);(H/'main.py').write_text(s,encoding='utf-8')
s=(F/'run.py').read_text(encoding='utf-8-sig').replace('Root-gated mechanical runtime fix; scientific adapter/worker unchanged.','Root-gated cross-moment pilot helper; original v3 execution ancestry retained.')
s=s.replace("'decode_then_pool'","'masked_cross_moment'").replace("'pool_then_decode'","'active_cross_moment'")
s=s.replace("'protocol.json'","'PROTOCOL.json'")
s=s.replace("'adapter/EXECUTION_MUTEX_REAL_REPORT.json','adapter/COLD_RECOVERY_MECHANICAL_REPORT.json','adapter/MECHANICAL_REPORT.json','adapter/SYNTHETIC_REPORT.json'","'adapter/ENGINEERING_SOURCE_REPORT.json','adapter/GENERATED_REPLAY_REPORT.json','adapter/ANCESTRY_BINDINGS.json','engineering/TENSOR_CONTRACT_REPORT.json'")
s=s.replace('net.pool_before_decode','net.cross_moment_active').replace('order_swap=gap(baseline,swapped)','cross_moment_toggle=gap(baseline,swapped)')
s=s.replace("scale=max(1.,model.scale,float(np.abs(expected).max(initial=0)),float(np.abs(parent).max(initial=0)));tolerance=32*np.finfo(np.float32).eps*scale","scale=max(1.,model.scale,float(np.abs(expected).max(initial=0)),float(np.abs(parent).max(initial=0)));tolerance=float(32*np.finfo(np.float32).eps*scale)")
# JSON safe only for NumPy scalar objects; no generic object/array conversion.
s=s.replace('def write(p,v):', '''def json_scalar(v):
    if type(v).__module__.startswith('numpy') and hasattr(v,'item') and getattr(v,'ndim',None)==0:return v.item()
    raise TypeError('Unsupported JSON object '+str(type(v)))
def write(p,v):''').replace('json.dumps(v,indent=2,allow_nan=False)','json.dumps(v,indent=2,allow_nan=False,default=json_scalar)')
# Root audit hashes must resolve to actual checked records, not just unchecked gate claims.
s=s.replace("    return g\ndef fixed_probe",'''    for rel,expected in g.get('audit_bindings',{}).items():
        target=(R/rel).resolve()
        if not target.is_relative_to(R.resolve()) or sha(target)!=expected:raise ValueError('Audit binding drift '+rel)
    required_audits={'reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json','reviews/LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json','reviews/LATENT_POOL_RUNTIME_V3_INDEPENDENT_REVIEW.json','reviews/PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json'}
    if not required_audits.issubset(g.get('audit_bindings',{})):raise ValueError('Missing parent/v3/diagnostic audit chain')
    return g
def fixed_probe''')
# Stop and duplicate guard precede numerical imports. Existing START can never authorize retrain.
s=s.replace("def gate():\n    p=", "def gate():\n    if (R/'STOP').exists() or (H/'STOP').exists():raise RuntimeError('Owned STOP before admission')\n    p=")
s=s.replace("g=gate();guard=new_guard();guard.admission()\n    # Original", "g=gate();guard=new_guard();guard.admission()\n    directory=H/'PRIVATE'/arm\n    if (directory/'START.json').exists() or (directory/'FIT_COMPLETE.json').exists():raise RuntimeError('Existing arm record; automatic fit retry prohibited')\n    # Original")
s=s.replace("def pair():\n    gate();", "def pair():\n    if (H/'PAIR_START.json').exists() or any((H/'PRIVATE'/a/'START.json').exists() for a in ('masked_cross_moment','active_cross_moment')):raise RuntimeError('Existing pair/arm start; no duplicate pair')\n    gate();")
# Second simultaneous learner gets a larger admission reserve; each actual start samples again.
s=s.replace('guard.admission(additional=1,minimum_gib=7.1)','gate();guard.admission(additional=1,minimum_gib=7.5 if running else 5.9)')
ast.parse(s);(H/'run.py').write_text(s,encoding='utf-8')
for name in ['LATENT_POOL_PARENT_ROOT_BOUNDARY_AUDIT.json','LATENT_POOL_PARENT_ROOT_BOUNDARY_COMPACT.json','LATENT_POOL_RUNTIME_V3_INDEPENDENT_REVIEW.json','PARENT_WORLD_DIAGNOSTIC_ROOT_RESULT_REVIEW.json']:
 p=R/'reviews'/name;raw=p.read_bytes();json.loads(raw.decode('utf-8-sig'));records.append(dict(path=str(p),sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw),read_only=True))
(H/'ANCESTRY_BINDINGS.json').write_text(json.dumps(dict(status='BOUND_READ_ONLY_V3_ANCESTRY_NOT_CURRENT_AUTHORIZATION',bindings=records,original_worker_invoked='learning_calls only; worker.run never invoked',old_actual_receipts='Original frozen proof remains read-only and scoped to original execution; copied helper hash unchanged except owned new main/run adaptations',current_actual_fits=0,current_checkpoint_loads=0,current_official_target_decodes=0,current_child_launches=0),indent=2),encoding='utf-8')
print(json.dumps({n:hashlib.sha256((H/n).read_bytes()).hexdigest() for n in ['main.py','run.py','cold_attempts.py','execution_mutex.py','resource_guard.py']},indent=2))
