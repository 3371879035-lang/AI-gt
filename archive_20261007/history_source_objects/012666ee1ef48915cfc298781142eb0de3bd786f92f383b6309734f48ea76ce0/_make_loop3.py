from pathlib import Path
src = Path(r"Z:\driver\loop2.py"); dst = Path(r"Z:\driver\loop3.py")
t = src.read_text(encoding="utf-8")
t = t.replace('LOGF = Z/"logs"/"loop2.out.txt"', 'LOGF = Z/"logs"/"loop3.out.txt"')
t = t.replace('LEDGER = Z/"research"/"loop2_ledger.jsonl"', 'LEDGER = Z/"research"/"loop3_ledger.jsonl"')
t = t.replace('tag = "loop2_%s_w%02d_a%02d_k%d"', 'tag = "loop3_%s_w%02d_a%02d_k%d"')
lines = t.splitlines(keepends=True)
out = []
for ln in lines:
    if "rng.uniform(0.68, 0.78)" in ln:
        out.append('        w = round(rng.uniform(0.58, 0.70), 2); a = round(rng.uniform(0.18, 0.40), 2)\n')
    elif "rng.choice([16, 20, 24, 29])" in ln:
        out.append('        k = rng.choice([6, 8, 10, 12, 16])\n')
    elif 'rng.choice(["mean", "mean", "mean", "mean", "median"])' in ln:
        out.append('        kind = rng.choice(["mean", "median", "median"])\n')
    else:
        out.append(ln)
dst.write_text("".join(out), encoding="utf-8")
import py_compile; py_compile.compile(str(dst), doraise=True)
print("loop3 created:", "0.58, 0.70" in dst.read_text(encoding="utf-8"), "| k-set:", "[6, 8, 10, 12, 16]" in dst.read_text(encoding="utf-8"))
