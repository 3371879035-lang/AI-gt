# V4 Dream-RSI × RRSI-lite discovery log

1. Dream-RSI proposed broad families: all-pair spline models, RBF-SVR diversity, residual archaeology, second interactions, and residual simplification.
2. RRSI stopped the broad all-pair Iron search early after unstable worlds appeared.
3. Multi-world residual archaeology identified `all_quality × coal_rate` as the dominant Iron interaction. Its main-function gain was positive in every proposal world.
4. After the full residual family was reattached, the interaction still improved Iron in all critic worlds.
5. RRSI then favored a **shallower depth-1 residual** over depth 2/3, because the stronger explicit main function had already absorbed the stable structure.
6. Three independent final worlds kept the depth-1 branch positive.
7. A full three-seed audit also stayed positive (+0.0227457 score contribution).
8. A second Iron interaction was rejected: its robust gain was too small for the added complexity.
9. RBF-SVR was rejected because standalone Iron WMAPE was far behind the 3.6–3.7% regime.
10. Time depth-1 looked good in tuning but failed audit in two of three worlds, so V4 freezes V3 Time exactly.
11. raw-space residuals, log-MAE residuals, and global calibration were also rejected after audit instability.
12. Final V4 therefore changes **one mechanism only**: Iron gets the explicit `all_quality × coal_rate` surface plus a pruned depth-1 residual learner.
