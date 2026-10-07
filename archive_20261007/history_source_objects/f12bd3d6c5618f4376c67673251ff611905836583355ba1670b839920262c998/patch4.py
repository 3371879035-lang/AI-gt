from pathlib import Path
p = Path(r'X:\work\repro\overnight.py'); t = p.read_text(encoding='utf-8')
start = t.find("    d = np.abs(np.array([float(x) for x in np.genfromtxt(chk")
if start >= 0:
    end = t.find('\n', t.find(')', start))
    t = t[:start] + "    # (delta vs parent is reported separately in the digest)\n" + t[end+1:]
    p.write_text(t, encoding='utf-8'); print('freeze debug line removed')
else:
    print('line not found (ok)')
