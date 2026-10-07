from pathlib import Path
import hashlib, zipfile
Z = Path(r"D:\AI+钢铁1")
def h(tag, d="DELIVER_22/nb6_final"):
    p = Z/d/("求放过_%s_bf_tap_predict_round2.zip" % tag)
    if not p.exists():
        p = Z/("求放过_%s_bf_tap_predict_round2.zip" % tag)
    zb = p.read_bytes(); inner = zipfile.ZipFile(p).read("result.csv")
    return p, hashlib.sha256(zb).hexdigest()[:16], hashlib.sha256(inner).hexdigest()[:16]
rows = []
CAND = [
    ("nb6_s75_champ", "nb6_final", -0.0511, 0.0514, "10/10/10", "champion iron (byte-identical)"),
    ("nb6_s75_k175",  "nb6_final", -0.0511, 0.0514, "10/10/10", "iron e0+1.75*(a0-e0) (unproven +~0.001)"),
    ("nb6_s100_champ","nb6_final", -0.0592, 0.0685, "10/9/10", "champion iron"),
    ("nb6_s100_k175", "nb6_final", -0.0592, 0.0685, "10/9/10", "iron k=1.75"),
    ("nb2_pure",      "nb2_current_env", -0.0358, 0.0, "10/9/9", "pure retrained base, champion iron (clean drift test)"),
    ("nb2_mix_p20",   "nb2_current_env", -0.0277, None, "--", "half shipped base hedge"),
]
SLOPE = 0.045  # W07b receipt-calibrated score per local second
lines = ["# PLAYBOOK 2026-10-02 (corrected, receipt-calibrated)", "",
         "RULES (official PDF): 5 submissions/day, leaderboard LIVE, **the LAST submission is what counts**.",
         "Slope: W07b receipt gives ~0.045 score per local second of dMAE (conservative; audit-confirmed).",
         "Iron k=1.75 is a separate unproven lever worth ~+0.001 if it holds (k=3.5 receipt was slightly negative).", "",
         "| ticket | local dMAE vs T2 | fold consistency | max partition shift | calibrated expected | zip16 | inner16 |",
         "|---|---:|---|---:|---|---|---|"]
for tag, d, dmae, disp, neg, note in CAND:
    p, zh, ih = h(tag, d)
    gain = SLOPE*abs(dmae) + (0.001 if tag.endswith("k175") else 0.0)
    lines.append("| %s | %.4f | %s | %s | **%.4f** (want > 96.5134) | %s | %s |" % (
        tag, dmae, neg, ("%.4f" % disp) if disp else "-", 96.5116+gain, zh, ih))
lines += ["",
  "## 3-slot plan (each receipt is a real submission; the last one stands)",
  "1. **nb6_s75_champ** - first shot. Calibrated expectation 96.5139 (range 96.5138..96.5157).",
  "   - if it scores >= 96.5140 -> the drift transfers; continue.",
  "   - if it scores < 96.5134 -> the drift does NOT transfer; do NOT escalate; go to step 3c.",
  "2. **nb6_s75_k175** (or nb6_s100_k175 if shot 1 scored >= 96.5150) - second shot, add the iron lever / more lambda.",
  "3. Final shot (the last one that counts):",
  "   a. if shots 1-2 both >= 96.5145 -> submit **nb6_s100_k175** (biggest local effect).",
  "   b. if shots 1-2 are >= 96.5138 -> submit **nb6_s75_k175** (best risk-adjusted).",
  "   c. if any shot scored < 96.5134 -> **re-submit the best-scoring ticket of the day** (do not end on a loser).",
  "",
  "## Not to do",
  "- Do not submit nb6_s100 first (max regret if the drift fails).",
  "- Do not end the day with an untested aggressive ticket.",
  "- Nothing is auto-submitted by the assistant.", ""]
txt = chr(10).join(lines)
(Z/"PLAYBOOK_20261002.md").write_text(txt, encoding="utf-8")
(Z/"DELIVER_22"/"PLAYBOOK_20261002.md").write_text(txt, encoding="utf-8")
print(txt)