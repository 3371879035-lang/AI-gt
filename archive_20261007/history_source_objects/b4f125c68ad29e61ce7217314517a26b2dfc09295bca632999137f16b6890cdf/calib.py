import numpy as np
MT = 126.3738
# calibration points (official): T2 = 0 gain at shape 0; W07b = +0.0014 at shape -0.0302
shape_w, gain_w = 0.0302, 0.0014
slope = gain_w / shape_w                      # points per unit local shape (fold space)
print("calibrated slope: %.5f score points per local second of shape" % slope)
print("  (implies local->official transfer ~ %.0f%% at 0.5 deployment factor)" % (100*slope*MT/50/0.5))
tickets = [("rally w0.67/a0.28/k26 (safest)", 0.0232, 0.0257),
           ("balanced w0.70/a0.40/k24",      0.0302, 0.0384),
           ("aggressive w0.74/a0.45/k16",    0.0352, 0.0492),
           ("W07b (official +0.0014)",       0.0302, 0.0522)]
print()
print("%-32s %8s %8s %14s" % ("ticket", "shape", "disp", "expected gain"))
for name, s, d in tickets:
    print("%-32s %8.4f %8.4f %+14.4f" % (name, s, d, slope*s))
