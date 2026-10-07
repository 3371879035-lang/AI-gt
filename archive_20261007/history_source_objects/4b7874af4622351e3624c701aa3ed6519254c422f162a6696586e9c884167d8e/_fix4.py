from pathlib import Path
p = Path(r"Z:\driver\dream_loop.py"); t = p.read_text(encoding="utf-8")
old = '    cols = [idx[f] for f in mut["feats"]]'
new = '''    # RRSI constraint: an interaction may not reference a feature outside the subset
    need = [x for pr in mut["pairs"] for x in pr]
    for x in need:
        if x not in mut["feats"]: mut["feats"].append(x)
    cols = [idx[f] for f in mut["feats"]]'''
assert old in t; t = t.replace(old, new, 1)
p.write_text(t, encoding="utf-8"); print("dream_loop patched: pairs auto-include their features")
