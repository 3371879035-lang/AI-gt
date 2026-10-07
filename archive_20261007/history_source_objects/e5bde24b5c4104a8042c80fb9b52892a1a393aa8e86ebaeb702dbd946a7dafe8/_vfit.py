import numpy as np
# (signed mean shift vs T2 in seconds, official delta time_wmape)
pts = [(-0.0254, +0.000021), (0.0000, 0.0), (+0.0542, +0.000078), (+0.0728, +0.000052),
       (+0.0943, +0.000099), (+0.1142, +0.000128)]
xs = np.array([p[0] for p in pts]); ys = np.array([p[1] for p in pts])
# V-model through origin: delta = b*|shift|
absx = np.abs(xs)
b = float((absx @ ys) / (absx @ absx))
pred = b*absx
ss = 1 - float(((ys-pred)**2).sum() / ((ys-ys.mean())**2).sum())
print("V-model  delta_wmape = %.6f * |shift_seconds|   R2=%.3f" % (b, ss))
print("%-28s %9s %11s %11s" % ("official receipt", "shift", "actual", "model"))
for (x, y) in pts: print("%-28s %+9.4f %+11.6f %+11.6f" % ("", x, y, b*abs(x)))
print()
print("mean score cost per second of shift: %.4f points" % (b*100*0.5*2*0.5))  # score=100(1-0.5*(.)) -> dScore=-50*dWmape
print("dScore = -50 * delta_wmape  =>  1 s of mean shift costs %.4f points" % (50*b))
print()
rem = [("T5_A5_final", +0.0002, 0.0536), ("T5_best_r400", +0.0257, 0.0836), ("T5_A3_final", +0.0311, 0.1032),
       ("T5_A4best", +0.0395, 0.1158), ("T5_best_r6", +0.1142, 0.1255)]
print("%-16s %9s %9s %11s %11s" % ("remaining", "shift", "mean|dev|", "model_dwmape", "expected_score"))
for n, s, m in rem:
    print("%-16s %+9.4f %9.4f %+11.6f %11.4f" % (n, s, m, b*abs(s), 96.5116 - 50*b*abs(s)))
