import json, hashlib, zipfile
from pathlib import Path
from datetime import datetime
import numpy as np
Z = Path("Z:/"); L = Z/"research"/"loop2_ledger.jsonl"; OUT = Z/"SUMMARY_LIVE.md"
rows = []
if L.exists():
    for ln in L.read_text(encoding="utf-8").splitlines():
        try: rows.append(json.loads(ln))
        except Exception: pass
rows = [r for r in rows if "obj" in r]
rows.sort(key=lambda r: r["obj"])
def fmt(r):
    return "| %s | %.2f | %.2f | %d | %.4f | %+.5f | %+.5f | %s | %+.5f |" % (
        r["kind"], r["w"], r["a"], r["k"], r["disp"], r["sel"], r["test"], r["neg"], r["obj"])
lines = ["# LIVE SUMMARY - %s" % datetime.now().strftime("%Y-%m-%d %H:%M"), "",
         "## loop2 (verified evaluator, self-check passed) - %d rounds logged" % len(rows), "",
         "### frontier by obj = sel + 60*disp (correct sign)", "",
         "| kind | w | a | k | disp | sel | test | neg | obj |", "|---|---|---|---|---|---|---|---|---|"]
for r in rows[:10]: lines.append(fmt(r))
if rows:
    b = rows[0]
    lines += ["", "**best**: %s w%.2f a%.2f k%d -> disp %.4f, sel %+.5f, test %+.5f, neg %s, obj %+.5f ; "
              "calibrated expectation %+.4f" % (b["kind"], b["w"], b["a"], b["k"], b["disp"], b["sel"], b["test"], b["neg"], b["obj"], 0.0464*abs(b["sel"]))]
lines += ["", "## tickets built by loop2 (auto)", "", "| file | zip sha16 | inner sha16 | mean|d| vs T2 |", "|---|---|---|---|"]
t2 = np.genfromtxt(r"D:\AI+钢铁\T2_repro_kit\result.csv", delimiter=",", dtype=None, encoding="utf-8", names=True)
t2t = np.array([float(x) for x in t2["pred_tap_time_len"]])
for p in sorted(Path(r"D:\AI+钢铁1").glob("求放过_loop2_*.zip")):
    with zipfile.ZipFile(p) as zf: b2 = zf.read("result.csv")
    import io
    d = np.genfromtxt(io.BytesIO(b2), delimiter=",", dtype=None, encoding="utf-8", names=True)
    tt = np.array([float(x) for x in d["pred_tap_time_len"]])
    lines.append("| %s | %s | %s | %.4f |" % (p.name, hashlib.sha256(p.read_bytes()).hexdigest()[:16],
                                              hashlib.sha256(b2).hexdigest()[:16], float(np.mean(np.abs(tt-t2t)))))
lines += ["", "## reference", "- official champion: **T2W07b = 96.5130** (+0.0014 vs T2 96.5116)",
          "- calibrated slope: 0.0464 score per local second of shape (from the W07b receipt)",
          "- trusted earlier tickets: rally 950ade2e / balanced 51b1981b / aggressive w74a45k16 1ac785c7",
          "- FORBIDDEN: mix_hub10 ba83c840, mix_hub20 d10cdc5d (deployment mismatch); VOID: all multi_* (self-check 2x off)"]
OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines[:16]))
