from pathlib import Path
p = Path(r'Z:/driver/freeze_a4b.py')
t = p.read_text(encoding='utf-8')
old = "    elif t=='p2': r['pair_names']=P0[:2]"
assert old in t, 'anchor missing'
new = old + "\n    elif t=='p3': r['pair_names']=P0[:2]+[['hot_air_temp','coke_rate']]"
p.write_text(t.replace(old, new), encoding='utf-8')
print('p3 branch added')
