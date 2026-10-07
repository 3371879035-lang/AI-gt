from pathlib import Path
# driver: ensure the full parent seed set on every fold
p = Path(r'X:\work\repro\overnight.py'); t = p.read_text(encoding='utf-8')
old = "ensure_pool(['base'], [260931,260932,260933,260934])"
new = "ensure_pool(['base'], [260927, 260928, 260931, 260932, 260933, 260934])"
assert old in t, 'driver pattern missing'
p.write_text(t.replace(old, new), encoding='utf-8')
# smoke: same
s = Path(r'X:\work\repro\smoke.py'); ts = s.read_text(encoding='utf-8')
ts = ts.replace("g[\"ensure_pool\"]([\"base\"], [260931, 260932, 260933, 260934])",
                "g[\"ensure_pool\"]([\"base\"], [260927, 260928, 260931, 260932, 260933, 260934])")
s.write_text(ts, encoding='utf-8')
print('patched driver + smoke')
