from pathlib import Path
p = Path(r'X:\work\repro\overnight.py')
t = p.read_text(encoding='utf-8')
old = "STOP = ROOT/'STOP'"
new = "STOP = ROOT/'STOP_T5_qiufangguo'"
if old in t:
    p.write_text(t.replace(old, new), encoding='utf-8')
    print('STOP path isolated')
else:
    print('already isolated:', new in t)
