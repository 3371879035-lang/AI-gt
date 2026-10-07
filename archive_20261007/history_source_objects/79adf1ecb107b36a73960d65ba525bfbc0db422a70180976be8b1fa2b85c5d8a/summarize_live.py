"""Live summariser: every 30 min aggregates the multi-direction ledger + logs into Z:\SUMMARY_LIVE.md
(progress counts, frontier by the corrected objective, tickets built, and the trusted/forbidden lists)."""
import json, time
from pathlib import Path
Z = Path("Z:/"); LEDGER = Z/"research"/"multi_ledger.jsonl"; OUT = Z/"SUMMARY_LIVE.md"
TRUSTED = [("safest", "求放过_rally_w67_a28_k26_mae_bf_tap_predict_round2.zip", "950ade2e5c5f1230", "-0.0232", "0.0257", "+0.0011"),
           ("balanced", "求放过_balanced_w70a40k24_bf_tap_predict_round2.zip", "51b1981b26d4356c", "-0.0302", "0.0384", "+0.0014"),
           ("aggressive", "求放过_w74a45k16_robust_bf_tap_predict_round2.zip", "1ac785c7ac7e7aae", "-0.0352", "0.0492", "+0.0016")]
FORBIDDEN = [("求放过_mix_hub10_bf_tap_predict_round2.zip", "ba83c840817587a2", "deployment/validation mismatch (mean|d| 2.12 s)"),
             ("求放过_mix_hub20_bf_tap_predict_round2.zip", "d10cdc5d2edec44c", "deployment/validation mismatch (mean|d| 4.22 s)")]
while True:
    rows = []
    if LEDGER.exists():
        for ln in LEDGER.read_text(encoding="utf-8").splitlines():
            try: rows.append(json.loads(ln))
            except Exception: pass
    rows = [r for r in rows if "obj" in r]
    lines = ["# LIVE SUMMARY - %s" % time.strftime("%Y-%m-%d %H:%M"), "",
             "## multi-direction training loop", "- rounds logged: **%d**" % len(rows), ""]
    if rows:
        rows.sort(key=lambda r: r["obj"])
        lines += ["### frontier (by obj = sel + 60*disp)", "",
                  "| # | kind | w | a | k | x | disp | sel | test | neg | obj |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate(rows[:8], 1):
            lines.append("| %d | %s%s | %.2f | %.2f | %d | %.1f | %.4f | %+.5f | %+.5f | %s | %+.5f |" % (
                i, r.get("kind",""), ("/" + r["tag"]) if r.get("tag") else "", r["w"], r["a"], r["k"], r.get("extra",1.0),
                r["disp"], r["sel"], r["test"], r.get("neg",""), r["obj"]))
        best = rows[0]
        lines += ["", "**best so far**: %s (disp %.4f, sel %+.5f, test %+.5f)" % (
            best.get("kind","") + ("/" + best["tag"] if best.get("tag") else ""), best["disp"], best["sel"], best["test"]),
                  "**auto-built tickets**: " + (", ".join(sorted(p.name for p in (Path(r'D:\AI+钢铁1')).glob('求放过_multi_*.zip'))) or "none yet"), ""]
    lines += ["## trusted tickets (QA passed)", "", "| tier | file | zip sha16 | shape | disp | calibrated |", "|---|---|---|---|---|---|"]
    for t in TRUSTED:
        lines.append("| %s | %s | %s | %s | %s | %s |" % t)
    lines += ["", "## DO-NOT-SUBMIT", ""]
    for f, sha, why in FORBIDDEN:
        lines.append("- %s (%s) - %s" % (f, sha, why))
    lines += ["", "reference: official champion **T2W07b = 96.5130** (+0.0014 vs T2 96.5116); "
                  "calibrated slope 0.0464 score per local second of shape (from the W07b receipt)."]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[%s] summary written (%d rounds)" % (time.strftime("%H:%M"), len(rows)), flush=True)
    time.sleep(1800)
