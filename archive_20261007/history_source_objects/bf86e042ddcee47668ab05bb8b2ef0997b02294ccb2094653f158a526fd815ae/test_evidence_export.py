"""Integration check against the completed local runs, when available."""
import hashlib
import importlib.util
import json
from pathlib import Path
import pytest

HERE=Path(__file__).resolve().parent;REPO=HERE.parents[1]


def test_export_never_rewrites_execution_inputs():
    receipts=[HERE/f'runs/r{n}_dev0/EXECUTION.json' for n in (12,13)]
    if not all(p.exists() for p in receipts):
        pytest.skip('Completed local experiment runs are required for this integration check')
    inputs={}
    for p in receipts:inputs.update(json.loads(p.read_text('utf8'))['input_sha256'])
    def verify():
        for path,digest in inputs.items():
            assert hashlib.sha256((REPO/path).read_bytes()).hexdigest()==digest,path
    verify()
    spec=importlib.util.spec_from_file_location('_test_evidence_summary',HERE/'summarize.py')
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    m.main()
    verify()
