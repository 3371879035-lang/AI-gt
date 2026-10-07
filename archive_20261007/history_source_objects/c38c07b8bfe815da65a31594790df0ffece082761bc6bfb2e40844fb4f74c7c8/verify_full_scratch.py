# -*- coding: utf-8 -*-
"""全量从零校验：冷训练铁模型 + 181 个专家全量重训 -> 组装 -> 与榜面提交比对。

前置：
  1) 铁侧冷训练:  cd AIC-2026-53177580-代码工程/iron_pipeline && python run.py train --data-dir ../../官方数据目录 --model-dir ../../cold_model
                  python run.py predict --data-dir ../../官方数据目录 --model-dir ../../cold_model --out-dir ../../cold_iron_out
  2) 时间专家全量重训: python AIC-2026-53177580-代码工程/time_pipeline/重训专家/retrain_all_experts.py --workers 16
用法:
  python verify_full_scratch.py <作品根目录> <冷训练铁推理目录> <专家重训目录>
"""
import sys, json, csv, hashlib
from pathlib import Path
import numpy as np
MAT = Path(sys.argv[1]).resolve()
COLD = Path(sys.argv[2]).resolve()
WORK = Path(sys.argv[3]).resolve()
EXPECT = "bab16175ba0dc8e921c55b65537e17e66aaf0c144f77b51f935f4cab51c0eb28"
TIME = MAT / "AIC-2026-53177580-模型文件" / "time"
keys = json.loads((TIME / "expert_keys.json").read_text(encoding="utf-8"))
T141 = np.vstack([np.load(WORK / ("%s_%s_%s.npy" % (f, v, s))) for f, v, s in keys])
T40 = np.vstack([np.load(WORK / ("poolT_base_%d.npy" % s)) for s in range(500001, 500041)])
with np.load(TIME / "experts_full_time.npz") as z:
    d141 = float(np.abs(T141 - z["pool"]).max())
d40 = float(np.abs(T40 - np.stack([np.load(TIME / "poolT" / ("t_%d.npy" % s)) for s in range(500001, 500041)])).max())
ids = [str(x) for x in json.loads((MAT / "AIC-2026-53177580-模型文件" / "inputs" / "sample_ids.json").read_text(encoding="utf-8"))]
iron = [r[1] for r in list(csv.reader((COLD / "result.csv").open(encoding="utf-8-sig")))[1:]]
e235 = np.array([float(r[2]) for r in list(csv.reader((TIME / "e235_time_package_result.csv").open(encoding="utf-8-sig")))[1:]])
pool = np.median(np.vstack([T141, T40]), axis=0)
pool = pool - (pool.mean() - e235.mean())
t = 0.70 * e235 + 0.30 * pool
t = t - (t.mean() - 126.24783052173914)
buf = "sample_id,pred_tap_iron,pred_tap_time_len\n" + "".join("%s,%s,%.10f\n" % (s, a, b) for s, a, b in zip(ids, iron, t))
sha = hashlib.sha256(buf.encode()).hexdigest()
print("重训专家 vs 冻结预测: 141 max|Δ|=%.3g, 40 max|Δ|=%.3g" % (d141, d40))
print("全量从零组装 sha256:", sha)
print("与榜面提交逐字节一致:", sha == EXPECT)
sys.exit(0 if sha == EXPECT else 1)