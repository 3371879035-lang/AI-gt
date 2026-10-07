from pathlib import Path
p = Path(r'X:\work\repro\build_folder.py')
t = p.read_text(encoding='utf-8')
old_fn = """def model_dir():
    for base in (HERE.parent, HERE.parent.parent):
        for cand in list(base.glob('*' + '\u6a21\u578b\u6587\u4ef6')) + [base/'model']:
            if (cand/'experts').is_dir() and (cand/'mdv2_time.npz').exists():
                return cand
    raise FileNotFoundError('model folder not found (expected <\u7f16\u53f7>-\u6a21\u578b\u6587\u4ef6/ or model/)')"""
new_fn = """def model_dir():
    cands = []
    for base in (HERE.parent, HERE.parent.parent, HERE.parent.parent.parent):
        if base.is_dir():
            cands += [base/'model'] + sorted(base.glob('*' + '\u6a21\u578b\u6587\u4ef6'))
    for cand in cands:
        for root in (cand, cand/'model'):
            if (root/'experts').is_dir() and (root/'mdv2_time.npz').exists():
                return root
    raise FileNotFoundError('model folder not found; searched: ' + ', '.join(str(c) for c in cands))"""
if old_fn in t:
    t = t.replace(old_fn, new_fn); print('model_dir patched')
else:
    print('model_dir pattern NOT found (skipped)')
t = t.replace("shutil.copytree(PKG/'model', md/'model')", "shutil.copytree(PKG/'model', md, dirs_exist_ok=True)")
p.write_text(t, encoding='utf-8')
print('flatten copy:', "dirs_exist_ok=True" in t)
