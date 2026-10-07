"""Execute byte-identical copied old sources under private module names.

No sys.path insertion and no sys.modules['model_common'] replacement. Only the
copied TensorANOVA module's import of model_common is redirected to its own
copied dependency through that module's private builtins import function.
"""
import builtins
import hashlib
import importlib.util
import sys
from pathlib import Path

EXPECTED = {
    'tensor_anova.py':'56a1088906bec3db68049447b297976e2c07ea1754a29e68da452993ebc67a7c',
    'model_common.py':'7e5985cb6f2ef012bf3a30e74999860f030b94133494ceee8738f93ff42f02bd',
}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_replay():
    root=Path(__file__).resolve().parent/'source_replay'
    for name,digest in EXPECTED.items():
        if sha(root/name)!=digest:raise AssertionError('Copied source digest mismatch '+name)
    prefix='_e250_head_forensic_344cd5c1a8e3807b7ece'
    dependency_name=prefix+'_model_common'
    graph_name=prefix+'_tensor_anova'
    if graph_name in sys.modules:
        return sys.modules[graph_name],sys.modules[dependency_name]
    if dependency_name in sys.modules:
        raise RuntimeError('Partial private replay module registration')
    dep_spec=importlib.util.spec_from_file_location(dependency_name,root/'model_common.py')
    dependency=importlib.util.module_from_spec(dep_spec)
    sys.modules[dependency_name]=dependency
    try:
        dep_spec.loader.exec_module(dependency)
        graph_spec=importlib.util.spec_from_file_location(graph_name,root/'tensor_anova.py')
        graph=importlib.util.module_from_spec(graph_spec)
        original_import=builtins.__import__
        def private_import(name,globals=None,locals=None,fromlist=(),level=0):
            if name=='model_common' and level==0:
                return dependency
            return original_import(name,globals,locals,fromlist,level)
        graph.__dict__['__builtins__']={**vars(builtins),'__import__':private_import}
        sys.modules[graph_name]=graph
        exec(compile((root/'tensor_anova.py').read_bytes(),str(root/'tensor_anova.py'),'exec'),graph.__dict__)
        return graph,dependency
    except BaseException:
        sys.modules.pop(graph_name,None)
        sys.modules.pop(dependency_name,None)
        raise
