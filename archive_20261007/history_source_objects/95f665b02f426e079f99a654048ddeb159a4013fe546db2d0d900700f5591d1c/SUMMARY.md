ONE authorized actual57 teacher/first64 selection-fit-X benchmark completed. Status ACTUAL64_X_ONLY_ANALYTIC_PARITY_PASS_PENDING_ROOT_REVIEW. No official target member was decoded, no official-label fitting/learning/scoring occurred, no BODY was updated, and no live D1 was changed. All analytical/thread source hashes remained frozen at the reviewed revisions; own threads drained and the single benchmark process exited0.

Serial analytical, thread4, thread8 and automatic forward anchors/raw96 all matched the golden source bitwise with maximum difference0. Fixed synthetic-cotangent VJPs and both full implicit/stopped derivatives on the explicit synthetic teacher-anchor+sin probe passed the PRESET root gates: relativeL2<=1e-5 and every tensor absolute error<=16*dtype_eps*max(1,maxabs(golden tensor)). No threshold was relaxed. HEAD/adjoint certificates and smooth transfer values were exactly identical; original source certificate pass tolerances were unchanged.

Golden derivative differences were identical across serial/thread4/thread8/auto:

| Probe | Relative L2 | Maximum absolute difference |
|---|---:|---:|
| Arbitrary fixed geometry cotangent VJP |3.529294914645205e-7|2.384185791015625e-6|
| Full implicit gradient |1.2409696531205669e-6|8.731149137020111e-10|
| Stopped gradient |2.2074018528569602e-7|4.0745362639427185e-10|

Observed phase timings/core equivalents, not an approved acceleration or full-training claim:

| Engine | Forward64 seconds | Arbitrary VJP64 seconds | Synthetic full+stopped64 seconds | Mean own core equivalents for full+stopped |
|---|---:|---:|---:|---:|
| Golden original |46.3187|49.4301|145.9923|0.9366|
| Serial analytical |3.9059|3.8808|11.8904|0.9672|
| Thread4 |4.5188|3.0869|10.0464|2.0094|
| Thread8 |6.4136|3.3996|13.4677|2.4631|
| Automatic |5.6996|2.8525|9.9262|2.4729|

More admitted threads did not monotonically reduce wall time. Thread4 admitted/observed4; thread8 admitted/observed8. Automatic capacity22 admitted12-15 per round and observed15 thread IDs. Observed thread count is not simultaneous CPU core utilization: automatic arbitrary-VJP mean own usage was3.1113 core equivalents, synthetic full+stopped mean2.4729; maximum sampled own usage over the run was3.2929. Actual all-core use was therefore NOT saturated.

Minimum sampled free RAM6396944384 bytes (~5.958GiB), above5GiB; reserve_violation=false. Peak own working609017856/private643727360 bytes. Model tensor contents/identities restored per-thread, original model-state hashes and theta0 hash unchanged, and all57 source/checkpoint backstops passed.

ACTUAL_REPORT.json is the full engineering artifact; PUBLIC_REPORT.json omits row indices/coefficients/tensor arrays. LOCAL_BINDINGS.json carries exact local fit scope and57 teacher provenance; LOCAL_SYNTHETIC_PROBES.npz records the authorized local features and explicit synthetic probe/cotangents. Per-tensor derivative metrics are retained in VJP_* and IMPLICIT_* JSONs. PROCESS_IDENTITY.json records exact PID/create_time/exe/cmdline and script/root gate SHA. Root must read this report before making acceleration claims or approving any live/scientific integration.
