from pathlib import Path
p = Path(r'X:\work\repro\build_folder.py')
t = p.read_text(encoding='utf-8')
old = "    p = Path(out_path) if out_path else ROOT/'result.csv'"
new = "    p = Path(out_path) if out_path else Path.cwd()/'result.csv'"
print('found:', old in t)
t = t.replace(old, new)
p.write_text(t, encoding='utf-8')
# verification target also becomes cwd
t2 = p.read_text(encoding='utf-8')
t2 = t2.replace("out = sim/'result.csv'", "out = Path(r'C:\\Windows\\Temp')/'result.csv'")
print('verif patched:', "Path(r'C:\\\\Windows\\\\Temp')/'result.csv'" in t2)
p.write_text(t2, encoding='utf-8')
