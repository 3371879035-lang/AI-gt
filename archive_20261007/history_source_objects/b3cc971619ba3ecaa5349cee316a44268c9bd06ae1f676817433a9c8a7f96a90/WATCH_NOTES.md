
--- note @ 04:21 ---
VERIFY dev0 cand 0.03788 base 0.03770 best_w 0.1 gain -0.00000
=== verified done: 1 ===
=== per-scope best ===
== iron (90 gens)
  +0.0094 g_iron_12    {"act": "gelu", "arch": "ln", "batch": 64, "depth": 3, "dropout": 0.15, "ema": 0.0, "feat": "top12", "ftrans": "power2",
  +0.0087 c_iron_8     {"act": "silu", "arch": "plain", "batch": 512, "depth": 4, "dropout": 0.0, "ema": 0.99, "feat": "top12", "ftrans": "sqrt
== time (49 gens)
  +0.0029 c_time_2     {"act": "silu", "arch": "ln", "batch": 64, "depth": 6, "dropout": 0.15, "ema": 0.0, "feat": "top12", "ftrans": "sqrt", "
  +0.0016 c_time_14    {"act": "relu", "arch": "ln", "batch": 512, "depth": 5, "dropout": 0.15, "ema": 0.99, "feat": "all", "ftrans": "power2",
