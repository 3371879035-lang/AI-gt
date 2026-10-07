from pathlib import Path
p = Path(r"Z:\driver\loop2.py")
lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
out = []
for ln in lines:
    if "rng.uniform(0.62, 0.76)" in ln:
        out.append('        w = round(rng.uniform(0.68, 0.78), 2); a = round(rng.uniform(0.35, 0.52), 2)\n')
    elif "rng.choice([12, 16, 20, 24, 29])" in ln:
        out.append('        k = rng.choice([16, 20, 24, 29])\n')
    else:
        out.append(ln)
p.write_text("".join(out), encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True)
t = p.read_text(encoding="utf-8")
print("patched:", "0.68, 0.78" in t, "| k-list:", "[16, 20, 24, 29]" in t)
