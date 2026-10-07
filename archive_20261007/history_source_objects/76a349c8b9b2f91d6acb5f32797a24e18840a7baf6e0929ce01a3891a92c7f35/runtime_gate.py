"""Read-only reviewed parallel integration gate; never reads outcome values."""
from pathlib import Path
import hashlib
import json

D1_FAMILY = 'MODEL_DREAM_D1_EXCLUDED_BILEVEL_BODY'
REQUIRED = ('runner.py', 'dream_runtime/parallel_next/adapter_v2.py',
            'dream_runtime/parallel_next/runtime_gate.py', 'model_dream/parallel_next/policy_v2.py',
            'model_dream/replay.py')

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def read(path, default=None):
    try:
        return json.loads(Path(path).read_text('utf-8-sig'))
    except FileNotFoundError:
        return default

def validate(root):
    root = Path(root).resolve()
    gate = read(root/'reviews/MODEL_PARALLEL_RUNTIME_ROOT_REVIEW.json')
    if not gate or gate.get('status') != 'ROOT_MODEL_PARALLEL_POLICY_AND_RUNTIME_APPROVED':
        raise ValueError('Parallel model runtime source review required before dispatch')
    files = gate.get('source_files', {})
    if any(name not in files for name in REQUIRED):
        raise ValueError('Incomplete parallel runtime source bindings')
    if gate.get('policy_path') != 'model_dream/parallel_next/policy_v2.py':
        raise ValueError('Parallel gate policy mismatch')
    for name, bound in files.items():
        path = (root/name).resolve()
        if not path.is_relative_to(root) or sha(path) != bound:
            raise ValueError('Parallel model source changed/escaped; review required')
    return gate

def external_pending(root):
    """D1 is separate engineering work; full exact arm binding releases barrier.

    Absent/incomplete family review means pending. A malformed present review
    fails closed. Hashing complete reports does not expose their numeric fields.
    """
    root = Path(root).resolve()
    gate = read(root/'reviews/MODEL_DREAM_D1_ENGINEERING_FAMILY_ROOT_REVIEW.json')
    if gate is None:
        return [D1_FAMILY]
    if gate.get('status') != 'ROOT_D1_COMPLETE_ENGINEERING_FAMILY_REVIEWED' or gate.get('family') != D1_FAMILY or gate.get('complete_family') is not True:
        raise ValueError('Invalid D1 complete engineering family root review')
    dispatch = read(root/'model_execution/ACTUAL_DISPATCH_STATE.json', {})
    arms = set(dispatch.get('queued', [])) | set(dispatch.get('active', {})) | set(dispatch.get('finished', {}))
    bindings = gate.get('actual_report_bindings', [])
    if not arms or len(bindings) != len(arms) or {b.get('arm') for b in bindings} != arms:
        raise ValueError('Incomplete D1 engineering family arm review bindings')
    for binding in bindings:
        expected = root/'model_execution/actual_d1'/binding['arm']/'ACTUAL_REPORT.json'
        target = (root/binding['path']).resolve()
        if target != expected.resolve() or not target.is_relative_to(root/'model_execution/actual_d1') or sha(target) != binding['sha256']:
            raise ValueError('D1 complete report binding changed/escaped')
    return []
