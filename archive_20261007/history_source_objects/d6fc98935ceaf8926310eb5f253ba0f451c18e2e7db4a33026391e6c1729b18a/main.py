"""Lazy finite SOURCE adapter; root gate must precede numerical import."""
import ctypes
import hashlib
import importlib.util
import json
import os
from pathlib import Path

P = Path(__file__).resolve().parent
_NUMERIC = None


def _backend():
    global _NUMERIC
    gate_path = P / 'ROOT_GATE.json'
    if not gate_path.is_file():
        raise PermissionError('Missing ROOT_GATE; SOURCE cannot run official numerical work')
    gate = json.loads(gate_path.read_text('utf-8-sig'))
    if gate.get('status') != 'ROOT_APPROVED_ONE_BOUNDED_INTERNAL_PAIR':
        raise PermissionError('Wrong root scientific authority')
    if gate.get('source_peer_approved') is not True or gate.get('outer_labels_authorized') is not False or gate.get('automatic_fit_retry') is not False:
        raise PermissionError('Peer, outer-label and no-retry boundaries required')
    if gate.get('resource_contract') != dict(native_threads=1, interop_threads=1, preimport_gib=5.9, runtime_reserve_gib=5., total_core_cap=20, unknown_worker_gib=1.4):
        raise PermissionError('Fixed resource profile required')
    manifest = P / 'MANIFEST.json'
    if gate.get('manifest_sha256') != hashlib.sha256(manifest.read_bytes()).hexdigest():
        raise PermissionError('Exact source manifest required')
    bindings = gate.get('source_bindings', {})
    for name in ['source.py','main.py','PROTOCOL.json','GENERATED_REPORT.json']:
        if bindings.get(name) != hashlib.sha256((P/name).read_bytes()).hexdigest():
            raise PermissionError('Exact current source binding required: '+name)
    if os.name == 'nt':
        class S(ctypes.Structure):
            _fields_ = [('length',ctypes.c_ulong),('load',ctypes.c_ulong)] + [(k,ctypes.c_ulonglong) for k in ['total','avail','page','availpage','virt','availvirt','extended']]
        state=S();state.length=ctypes.sizeof(state)
        if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(state)) or state.avail/2**30 < 5.9:
            raise MemoryError('Preimport free5.9GiB required')
    for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        os.environ[key]='1'
    if _NUMERIC is None:
        spec=importlib.util.spec_from_file_location('fitX_decorrelation_numeric',P/'source.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        module.torch.set_num_threads(1)
        if module.torch.get_num_interop_threads()!=1:
            module.torch.set_num_interop_threads(1)
        module.native_contract();_NUMERIC=module
    return _NUMERIC


def fit_predict(*args, **kwargs):
    return _backend().fit_predict(*args, **kwargs)


class Model:
    @classmethod
    def load(cls, path):
        return _backend().Model.load(path)
