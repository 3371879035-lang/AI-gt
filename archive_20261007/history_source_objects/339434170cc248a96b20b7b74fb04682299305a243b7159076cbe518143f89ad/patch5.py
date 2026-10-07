from pathlib import Path
p = Path(r'X:\work\repro\overnight.py'); t = p.read_text(encoding='utf-8')
old = "    if not res['promoted'] and pass_id >= 4 and best is not None: break"
new = "    if best is not None and pass_id >= 6: break  # search saturated: freeze and report"
if old in t:
    p.write_text(t.replace(old, new), encoding='utf-8'); print('saturation break added')
else:
    print('pattern missing; adding fallback guard')
    t = t.replace("    digest(pass_id, notes)", "    digest(pass_id, notes)\n    if best is not None and pass_id >= 6: break")
    p.write_text(t, encoding='utf-8')
