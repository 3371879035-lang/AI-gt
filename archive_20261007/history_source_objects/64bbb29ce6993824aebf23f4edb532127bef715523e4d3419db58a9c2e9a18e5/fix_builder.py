from pathlib import Path
p = Path(r'X:\work\repro\build_folder.py')
t = p.read_text(encoding='utf-8')
before = t
t = t.replace("pred_tap_time_len" + chr(92) + "n')", "pred_tap_time_len" + chr(92)*2 + "n')")
t = t.replace("%.10f" + chr(92) + "n' % (sid, ir, tt)", "%.10f" + chr(92)*2 + "n' % (sid, ir, tt)")
p.write_text(t, encoding='utf-8')
print('changed:', t != before)
for line in t.splitlines():
    if 'f.write' in line: print('   ', line.strip()[:80])
