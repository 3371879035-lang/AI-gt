from pathlib import Path
import hashlib, zipfile, time
Z = Path(r"D:\AI+钢铁1")
items = [
 ("nb6_s75_k175","DELIVER_22/nb6_final","T2 + 0.75*(wide7 - T2), iron k=1.75", 0.0488, 0.001),
 ("nb6_s75_champ","DELIVER_22/nb6_final","T2 + 0.75*(wide7 - T2), champion iron", 0.0488, 0.0),
 ("nb6_s100_k175","DELIVER_22/nb6_final","T2 + 1.00*(wide7 - T2), iron k=1.75", 0.0592, 0.001),
 ("nb6_s100_champ","DELIVER_22/nb6_final","T2 + 1.00*(wide7 - T2), champion iron", 0.0592, 0.0),
 ("nb5_wide_k175","DELIVER_22/nb5_wide","w0.25 wide6 mixture, iron k=1.75", 0.0587, 0.001),
 ("nb4_opt_k175","DELIVER_22/nb4_opt","w0.25 ep500-blend mixture, iron k=1.75", 0.0527, 0.001),
 ("nb2_ep20_k175","DELIVER_22/nb2_current_env","w0.5 retrained base + pool, iron k=1.75", 0.0431, 0.001),
 ("nb2_ep20","DELIVER_22/nb2_current_env","w0.5 retrained base + pool, champion iron", 0.0431, 0.0),
 ("nb2_pure","DELIVER_22/nb2_current_env","pure retrained 17-seed base, champion iron", 0.0358, 0.0),
 ("nb2_mix_p20","DELIVER_22/nb2_current_env","half retrained + half shipped base + pool", 0.0277, 0.0),
]
lines = []
for tag, d, desc, dmae, ig in items:
    p = Z/d/(("求放过_%s_bf_tap_predict_round2.zip" % tag))
    if not p.exists(): lines.append("- %s MISSING (%s)" % (tag, p)); continue
    zb = p.read_bytes(); inner = zipfile.ZipFile(p).read("result.csv")
    gain = 0.1243*dmae + ig
    lines.append("- %-16s  pred score %.4f  (time +%.4f, iron +%.3f)  %s\n    %s\n    zip   %s\n    inner %s" % (
        tag, 96.5116+gain, 0.1243*dmae, ig, desc, p, hashlib.sha256(zb).hexdigest(), hashlib.sha256(inner).hexdigest()))
txt = """# BEST 2026-10-02 01:55 - recommendation for the 22:00 review (3 submission chances)
====================================================================================
Official anchors: T2 = 96.5116 (time 0.034711) | best receipt = T2W07b 96.5130 | current #1 = 96.53.

## What produced the jump
Re-training the SUBMITTED recipe (code/recipe.json + distribution.py) in the CURRENT environment gives
systematically better out-of-sample fold experts (same protocol that has been transferring at ~1/3):
  shipped seed 260927 foldMAE 4.7642  vs  retrained 4.7087   (-0.0555 s)
  shipped 6-expert mean   4.7415      vs  retrained 17-seed mean 4.6686 (-0.0729 s)
Then: MDV2 weight drops from 0.50 to 0.25 (the old anchor is now a drag), the pool blend a=0.05, and a
wide retrained base (17 seeds + 7 recipe variants). Local (fold, out-of-sample, globally neutralised):
  nb6_s100: dMAE vs T2 = -0.0592 s (fold-level dispersion 0.069, W07b passed at 0.052)
  nb6_s75 : dMAE vs T2 = -0.0488 s (dispersion 0.048 -> safest)
Iron: nested-CV over the V20Y extrapolation coefficient k: optimum 1.5-2.0 (0.03721) vs champion 2.5
(0.03723) -> k=1.75 gives ~+0.001 score. NN/CatBoost iron alternatives are far worse -> no other iron lever.

## Recommended 3 submissions (platform keeps best)
1. nb6_s75_k175   expected ~96.519   best risk-adjusted (dispersion below the W07b level)
2. nb6_s100_k175  expected ~96.520   maximum expected gain (dispersion at/above W07b level)
3. nb2_mix_p20    expected ~96.515   hedge if the retraining drift does not transfer (half shipped base)
   (alternative hedge with an independent family: DELIVER_22/求放过_w74a45k16_robust_..., expected ~96.513)

## All candidates (pred = 96.5116 + time_gain + iron_gain)
%s

## Risk statement
The gain comes from a real out-of-sample fold difference between shipped and retrained experts, but the
transfer to the official 322 rows is unproven: it is the same class of transfer that gave W07b +0.0014
(local -0.031). If the drift turns out to be a fold artifact, the nb2_mix/old-family tickets bound the
loss. Nothing was submitted automatically.
""" % chr(10).join(lines)
(Path(r"D:\AI+钢铁1")/"BEST_20261002.md").write_text(txt, encoding="utf-8")
(Path(r"D:\AI+钢铁1")/"DELIVER_22"/"README_TODAY.md").write_text(txt, encoding="utf-8")
print(txt[:2200])