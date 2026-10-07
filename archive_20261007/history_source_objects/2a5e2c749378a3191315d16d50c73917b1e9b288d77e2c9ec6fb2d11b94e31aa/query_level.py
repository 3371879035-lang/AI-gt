import json
from pathlib import Path
rows = []
for p in (r"Z:\research\t2_deep_dive\t2dd2_ledger.jsonl", r"Z:\research\t2_deep_dive\t2dd3_ledger.jsonl"):
    f = Path(p)
    if not f.exists(): continue
    for ln in f.read_text(encoding="utf-8").splitlines():
        try: r = json.loads(ln)
        except Exception: continue
        lv = r.get("level", 9)
        if isinstance(lv, (int, float)) and lv < 0.01:
            rows.append((r.get("sel_mean", 9), lv, r.get("arm", ""), r.get("sel_neg"), r.get("conf_neg"), r.get("test_neg"), r.get("gate")))
rows.sort()
print("configs with residual level < 0.01:", len(rows))
for d, lv, arm, sn, cn, tn, gate in rows[:12]:
    print("  %-22s sel %+.5f level %.4f  neg=%s/%s/%s gate=%s" % (arm, d, lv, sn, cn, tn, gate))
