"""Load only a trusted, hash-verified archived component teacher.

The historical adapter creates a module dynamically; it must be registered in a
fresh interpreter before unpickling its component instances. This does not make
pickle safe for untrusted files. Use only this project's trusted artifacts.
"""
from pathlib import Path
import hashlib
import joblib


def load_component_teacher(path,expected_sha256):
    path=Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=expected_sha256:
        raise ValueError('component teacher hash mismatch')
    from learners import _history_components
    _history_components()
    return joblib.load(path)
