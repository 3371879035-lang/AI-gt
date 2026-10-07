import time, json
from pathlib import Path
Z = Path("Z:/")
while time.strftime("%H:%M") < "10:00":
    out = ["# Overnight dashboard " + time.strftime("%F %T")]
    for f in sorted((Z/"logs").glob("*_rs.out.txt")):
        try: lines = [l for l in f.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
        except Exception: lines = []
        out.append("## " + f.name + "\n" + "\n".join(lines[-4:]))
    for f in sorted((Z/"research"/"overnight_rs").glob("*_ledger.jsonl")):
        try: recs = [json.loads(l) for l in f.read_text(encoding="utf-8").splitlines()]
        except Exception: recs = []
        if not recs: continue
        best = min(recs, key=lambda r: r.get("sel_mean", 9e9))
        gated = sum(1 for r in recs if r.get("gate"))
        out.append("## %s: %d evaluated, %d passed gate; best sel=%+.4f conf=%+.4f mut=%s" % (
            f.name, len(recs), gated, best.get("sel_mean", 0), best.get("conf_mean", 0), json.dumps(best.get("mut", best.get("arm", "")), ensure_ascii=False)[:160]))
    (Z/"DASHBOARD_OVERNIGHT.md").write_text("\n\n".join(out), encoding="utf-8")
    time.sleep(1200)
