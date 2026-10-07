from pathlib import Path
import hashlib, zipfile
Z = Path(r"D:\AI+钢铁1")
def h(tag, folder):
    p = Z/folder/("求放过_%s_bf_tap_predict_round2.zip" % tag)
    zb = p.read_bytes(); inner = zipfile.ZipFile(p).read("result.csv")
    return hashlib.sha256(zb).hexdigest(), hashlib.sha256(inner).hexdigest()
rows = [
 ("nb10_s100_k175", "DELIVER_22/nb10_honest", -0.0582, "30/30", 0.0598, 96.5142, 0.001),
 ("nb10_s100_champ","DELIVER_22/nb10_honest", -0.0582, "30/30", 0.0598, 96.5142, 0.0),
 ("nb10_s75_k175",  "DELIVER_22/nb10_honest", -0.0497, "30/30", 0.0449, 96.5138, 0.001),
 ("nb10_s75_champ", "DELIVER_22/nb10_honest", -0.0497, "30/30", 0.0449, 96.5138, 0.0),
 ("nb8_s100_k175",  "DELIVER_22/nb8_wide29",  -0.0633, "30/30", 0.0642, 96.5144, 0.001),
 ("nb6_s100_k175",  "DELIVER_22/nb6_final",   -0.0613, "30/30", 0.0695, 96.5144, 0.001),
]
lines = ["# FINAL SUMMARY 2026-10-02 (no submissions made by the assistant)", "",
 "Official anchors: displayed team best 96.5134 (artifact unknown per codex snapshot);",
 "hash-bound C063 receipt = 96.5076 (NOT 96.5134); leader boomboomfly = 96.5299; gap 0.0165.", "",
 "BEST HONEST BATCH: DELIVER_22/nb10_honest (base = 36 seeds of the recipe with inner_fraction=0.3).", "",
 "| ticket | local dMAE | folds | maxshift | calibrated | iron k1.75 | zip16 | inner16 |",
 "|---|---:|---|---:|---|---:|---|---|---|"]
for tag, folder, d, folds, mx, score, ig in rows:
    try:
        zh, ih = h(tag, folder)
    except Exception as e:
        zh, ih = "MISSING", str(e)[:20]
    lines.append("| %s | %+.4f | %s | %.4f | %.4f | %s | %s | %s |" % (tag, d, folds, mx, score, "+0.001" if ig else "-", zh[:16], ih[:16]))
lines += ["",
 "## What was established today",
 "1. Retraining the submitted recipe in the current environment gives better experts (same-seed -0.056; 17->29 seeds -0.006).",
 "2. inner_fraction=0.3 beats the default 0.2 by -0.0107 (36 seeds, no per-seed selection).",
 "3. The 7 loop8 variants (V7) are fold-inconsistent; their 4.634 mean is selection bias - not used in the honest batch.",
 "4. Honest frontier: base MAE 4.650-4.652; candidate dMAE -0.058 (lambda=1.0, 30/30 folds).",
 "5. C063 (hash-bound) = 96.5076; the 96.5134 attribution in the GitHub archive is wrong; the true artifact is unknown.",
 "",
 "## Killed today (with evidence)",
 "GitHub public solutions (none exist for the synthetic split) | real-data row matching (label agreement == random)",
 "| residual boosting (+0.156 worse) | structure variants (loop9 all worse) | classical heterogeneous ensembles (5.6-12.4 vs 4.67)",
 "| iron alternatives (0.11/0.0415 vs 0.0372) | knob screens (wd/width/depth/aux/lr/epochs all worse) | config seed-means (all worse).",
 "",
 "## Honest ceiling",
 "Local work is exhausted: the honest candidate maps to ~96.514 (+0.001 with iron k=1.75).",
 "Reaching the leader (96.5299) needs a transfer ratio ~4-6x the W07b-calibrated rate, or a new mechanism",
 "that has not been found in ~40 experiments today. The only remaining measurement is a real submission,",
 "which the user has deferred. No ticket was submitted by the assistant.",
 ""]
txt = chr(10).join(lines)
(Z/"FINAL_20261002.md").write_text(txt, encoding="utf-8")
(Z/"DELIVER_22"/"FINAL_20261002.md").write_text(txt, encoding="utf-8")
print(txt)