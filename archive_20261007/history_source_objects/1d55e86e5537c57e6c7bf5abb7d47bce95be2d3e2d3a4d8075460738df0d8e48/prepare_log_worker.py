"""Create an isolated adaptation of the already checked finite worker.
Never edit the physical-link source snapshot.
"""
from pathlib import Path
import ast
ROOT=Path(__file__).resolve().parent.parent
p=ROOT/'log_coordinate/source';p.mkdir(parents=True,exist_ok=True)
target=p/'log_worker.py';assert not target.exists()
s=(ROOT/'source/worker.py').read_text(encoding='utf-8')
s=s.replace('from engine import Engine',
    "sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'source'))\nfrom log_engine import Engine")
s=s.replace('ROOT = Path(__file__).resolve().parent.parent',
    "ROOT = Path(__file__).resolve().parents[2]\nRUNROOT = ROOT / 'log_coordinate'")
s=s.replace("ROOT / 'FREEZE.json'", "RUNROOT / 'FREEZE.json'")
old="""    for name, expected in freeze['source_sha256'].items():
        assert Path(name).name == name and sha(ROOT / 'source' / name) == expected, ('source', name)
"""
new="""    assert sha(ROOT / 'FREEZE.json') == freeze['original_freeze_sha256']
    for name, expected in freeze['original_source_sha256'].items():
        assert Path(name).name == name and sha(ROOT / 'source' / name) == expected, ('original source', name)
    for name, expected in freeze['source_sha256'].items():
        assert Path(name).name == name and sha(RUNROOT / 'source' / name) == expected, ('log source', name)
    original_report=read(ROOT / 'runs/M/COMPLETED.json')
    original_audit=read(ROOT / 'runs/M/AUDIT_COMPLETED.json')
    assert original_audit['pass'] and original_audit['completed_report_sha256']==sha(ROOT / 'runs/M/COMPLETED.json')
    assert original_report['freeze_sha256']==freeze['original_freeze_sha256']
    for point in original_report['evaluations']:
        for key in ('checkpoint','fit_eval','query_prediction'):
            assert sha(ROOT/point[key]['path'])==point[key]['sha256']
    assert sha(ROOT / 'runs/M/step00000.pt') == freeze['origin_checkpoint_sha256']
"""
assert old in s;s=s.replace(old,new)
s=s.replace("'packets': freeze['packet_sha256']}, max_updates=cap, device='cuda')",
    "'packets': freeze['packet_sha256']}, max_updates=cap, device='cuda', origin_checkpoint=ROOT / 'runs/M/step00000.pt')")
s=s.replace("choices=['M'], default='M'", "choices=['L'], default='L'")
s=s.replace("out = ROOT / ('engineering'", "out = RUNROOT / ('engineering'")
s=s.replace("ROOT / 'engineering/M/GATE.json'", "RUNROOT / 'engineering/L/GATE.json'")
s=s.replace("ROOT / 'ADMISSION.json'", "RUNROOT / 'ADMISSION.json'")
s=s.replace("f'M_step{e.step:05d}'", "f'L_step{e.step:05d}'").replace("'arm': 'M'", "'arm': 'L'")
before="""            initial = save_point(e, f, q, out)
            events = [e.update(), e.update()]"""
after="""            initial = save_point(e, f, q, out)
            oldfit=torch.load(ROOT/'runs/M/fit00000.pt',map_location='cpu',weights_only=False)
            oldquery=torch.load(ROOT/'runs/M/query00000.pt',map_location='cpu',weights_only=False)
            assert oldfit['ids']==f['ids'] and oldquery['ids']==q['ids']
            assert torch.allclose(e.predict(f['raw22']),oldfit['pred'],rtol=1e-6,atol=1e-5)
            assert torch.allclose(e.predict(q['raw22']),oldquery['pred'],rtol=1e-6,atol=1e-5)
            events = [e.update(), e.update()]"""
assert before in s;s=s.replace(before,after)
ast.parse(s);target.write_text(s,encoding='utf-8')
print('isolated_log_worker_created')
