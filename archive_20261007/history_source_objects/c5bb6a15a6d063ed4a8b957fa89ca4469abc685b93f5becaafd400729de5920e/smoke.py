import sys, time, numpy as np
src = open(r"X:\work\repro\overnight.py", encoding="utf-8").read()
head = src.split("T0 = time.time()")[0]
g = {"__name__": "smoke"}
exec(compile(head, "head", "exec"), g)
g["say"]("SMOKE start")
ok, bad = g["ensure_pool"](["base"], [260927, 260928, 260931, 260932, 260933, 260934])
g["say"]("parent pool fits ok=%d bad=%d" % (ok, bad))
print("parent self-paired dev0 (must be 0.0):", g["paired"](g["PARENT"], "dev0"))
print("parent self-paired dev2 (must be 0.0):", g["paired"](g["PARENT"], "dev2"))
r = g["judge"](g["PARENT"], "self_check")
print("self-check promoted (must be False):", r["promoted"])
try:
    ds, w = g["jackknife_weights"](g["PARENT"]); print("jackknife self deltas:", ["%+.6f" % x for x in ds])
except Exception as e: print("jackknife error:", type(e).__name__, str(e)[:90])
try:
    print("log-calib self deltas:", ["%+.6f" % x for x in g["log_calibration"](None, g["PARENT"])])
except Exception as e: print("log-calib error:", type(e).__name__, str(e)[:90])
g["digest"](0, ["smoke test"])
print("SMOKE ok")
