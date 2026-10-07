"""POOL141 复现脚本：等权平均 141 个自研专家的全量预测（每个专家由 code/ 里的脚本在官方数据上从零训练）。
用法: python assemble.py [out.csv]
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; IN=HERE/"inputs"
ids=json.loads((IN/"sample_ids.json").read_text(encoding="utf-8"))
iron=(IN/"e235_iron.txt").read_text(encoding="utf-8").splitlines()
with np.load(IN/"experts_full_time.npz") as z: A=z["pool"]
T=A.mean(0)
E235_MEAN=126.24783052173914
T=T-(T.mean()-E235_MEAN)
out=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"result.csv"
with open(out,"w",newline="",encoding="utf-8") as fh:
    fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for sid,ir,tv in zip(ids,iron,T): fh.write("%s,%s,%.10f\n"%(sid,ir,tv))
print("wrote",out,"sha256",hashlib.sha256(out.read_bytes()).hexdigest())