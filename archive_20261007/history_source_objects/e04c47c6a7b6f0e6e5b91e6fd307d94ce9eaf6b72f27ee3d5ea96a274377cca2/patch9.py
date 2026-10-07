from pathlib import Path
p = Path(r'X:\work\repro\overnight.py'); t = p.read_text(encoding='utf-8')
anchor = "    elif tag == 'w32': r['width'] = 32"
assert anchor in t
extra = anchor + "\n    elif tag == 'w28': r['width'] = 28"
t = t.replace(anchor, extra)
a2 = "    elif tag == 'd4': r['depth'] = 4"
assert a2 in t
t = t.replace(a2, a2 + "\n    elif tag == 'd5': r['depth'] = 5")
a3 = "    elif tag == 'p2': r['pair_names'] = P0[:2]"
assert a3 in t
t = t.replace(a3, a3 + "\n    elif tag == 'p3': r['pair_names'] = P0 + [['hot_air_temp','coke_rate']][:1] if False else P0[:2] + [['hot_air_temp','coke_rate']]")
p.write_text(t, encoding='utf-8')
print('cfg() extended: w28, d5, p3')
