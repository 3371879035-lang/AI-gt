from pathlib import Path
p = Path(r"Z:\driver\make_balanced.py")
lines = p.read_text(encoding="utf-8").splitlines(keepends=True)
out = []
for ln in lines:
    if ln.strip().startswith("for w, a, k, tag in"):
        out.append('    for w, a, k, tag in ((0.70, 0.40, 24, "balanced_w70a40k24"),):\n')
    else:
        out.append(ln)
p.write_text("".join(out), encoding="utf-8")
import py_compile; py_compile.compile(str(p), doraise=True); print("patched tuple")
