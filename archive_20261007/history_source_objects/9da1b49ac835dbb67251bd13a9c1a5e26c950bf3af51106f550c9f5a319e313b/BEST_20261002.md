# BEST 2026-10-02 01:55 - recommendation for the 22:00 review (3 submission chances)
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
- nb6_s75_k175      pred score 96.5187  (time +0.0061, iron +0.001)  T2 + 0.75*(wide7 - T2), iron k=1.75
    D:\AI+钢铁1\DELIVER_22\nb6_final\求放过_nb6_s75_k175_bf_tap_predict_round2.zip
    zip   ba3edd5be7d378fd818826a3d9d5615816dfefb8f5724f37bb60e18d11a1315d
    inner 0d2225b8c236c0503cf2a8a799c59b4f9eff6df65fe91d82adc87d366e6701e0
- nb6_s75_champ     pred score 96.5177  (time +0.0061, iron +0.000)  T2 + 0.75*(wide7 - T2), champion iron
    D:\AI+钢铁1\DELIVER_22\nb6_final\求放过_nb6_s75_champ_bf_tap_predict_round2.zip
    zip   b75344c3302ebbba0bc5b56c57ca15841724ad56afd9f5747760f9f4bbd539e3
    inner 05945ba2edf21a46f9b4e603792cb80a39b9f5b72cfbaa2cb2731491bba538cc
- nb6_s100_k175     pred score 96.5200  (time +0.0074, iron +0.001)  T2 + 1.00*(wide7 - T2), iron k=1.75
    D:\AI+钢铁1\DELIVER_22\nb6_final\求放过_nb6_s100_k175_bf_tap_predict_round2.zip
    zip   ef6c8d88c224feeccd0d4ab1fd7c677cb50f3919416d9e5010429044ab3d4824
    inner fa306dc575bfde61060821e753248c3aefbacad31c8e2bbedc77043e9502f476
- nb6_s100_champ    pred score 96.5190  (time +0.0074, iron +0.000)  T2 + 1.00*(wide7 - T2), champion iron
    D:\AI+钢铁1\DELIVER_22\nb6_final\求放过_nb6_s100_champ_bf_tap_predict_round2.zip
    zip   758e282867f21e31ec6ee10f5f3911d2888d121dcf9d968c0175427f60b6e725
    inner 336012f6bc5773745f76143a455860b19fc88b0930822ca2fb315e95f71346d2
- nb5_wide_k175     pred score 96.5199  (time +0.0073, iron +0.001)  w0.25 wide6 mixture, iron k=1.75
    D:\AI+钢铁1\DELIVER_22\nb5_wide\求放过_nb5_wide_k175_bf_tap_predict_round2.zip
    zip   c5d3d4d46b246872088501e36a696853397ba1542eab5265eebeaaadaaa2feb0
    inner 46b6768df3d6b5dc6b566720c3e9313c6b09bd302606e7821f11ac392ef55b18
- nb4_opt_k175      pred score 96.5192  (time +0.0066, iron +0.001)  w0.25 ep500-blend mixture, iron k=1.75
    D:\AI+钢铁1\DELIVER_22\nb4_opt\求放过_nb4_opt_k175_bf_tap_predict_round2.zip
    zip   49e4f810bcb58abdc353c96d140f6cc3b4d438e45e090e4d8a7b3b30ca4d16c3
    inner 3cfebd5ddac21ea1b94ac26d245be55f36c749a6d8d963872170258f2c65051f
- nb2_ep20_k175     pred score 96.5180  (time +0.0054, iron +0.001)  w0.5 retrained base + pool, iron k=1.75
    D:\AI+钢铁1\DELIVER_22\nb2_current_env\求放过_nb2_ep20_k175_bf_tap_predict_round2.zip
    zip   8a447312a866a35f54351ce8f0eb99cc191eac0730cabc4c28c6ed67d6125415
    inner deeb7384f8a34122395c32ef0adc43820d05b7603be34e84d2842f5dbed8bc26
- nb2_ep20          pred score 96.5170  (time +0.0054, iron +0.000)  w0.5 retrained base + pool, champion iron
    D:\AI+钢铁1\DELIVER_22\nb2_current_env\求放过_nb2_ep20_bf_tap_predict_round2.zip
    zip   0779333361de9ef370d60da79dbff23511a0121d461987ebf6ebf3a734fe2425
    inner 39d3588fc035b4b5249c7173e30a8c8710ce58992439c761766c4dc55382c65d
- nb2_pure          pred score 96.5160  (time +0.0044, iron +0.000)  pure retrained 17-seed base, champion iron
    D:\AI+钢铁1\DELIVER_22\nb2_current_env\求放过_nb2_pure_bf_tap_predict_round2.zip
    zip   9bc631648ccc07cf718577ec58425a5df0f013b13bd04f66b58a95ce6645fb5e
    inner 5db0e7a77481b9adced947ce512f02f8a09539504e18c4dd19f2f150eb4fd984
- nb2_mix_p20       pred score 96.5150  (time +0.0034, iron +0.000)  half retrained + half shipped base + pool
    D:\AI+钢铁1\DELIVER_22\nb2_current_env\求放过_nb2_mix_p20_bf_tap_predict_round2.zip
    zip   42868b415afc1493f714388ef955dad55ae7ca0e64c82a4e90edb028ecd38f30
    inner 6672cdcab771b65eee18728b9e150d432a192fae7cb21001c733578d766beddc

## Risk statement
The gain comes from a real out-of-sample fold difference between shipped and retrained experts, but the
transfer to the official 322 rows is unproven: it is the same class of transfer that gave W07b +0.0014
(local -0.031). If the drift turns out to be a fold artifact, the nb2_mix/old-family tickets bound the
loss. Nothing was submitted automatically.
