"""复现脚本：从 inputs/ 重建 result.csv（本包不依赖任何模型下载，仅用固化的模型预测数组）。
用法: D:\python\python.exe -X utf8 -B assemble.py [输出csv路径]
"""
import sys, json, os, hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent; IN=HERE/"inputs"
ids=json.loads((IN/"sample_ids.json").read_text(encoding="utf-8"))["ids"]
iron=[l.rstrip("\n") for l in (IN/"e235_iron.txt").read_text(encoding="utf-8").splitlines()]
with np.load(IN/"pool_full_time.npz") as z: A=z["pool"]
S=np.sort(A,0); k=int(len(A)*0.15); trim=S[k:len(A)-k].mean(0)
p25=np.load(IN/"tabpfn25_full.npy"); p35=np.load(IN/"tabpfn35_full.npy")
T=0.86*trim+0.10*p25+0.04*p35
e235_time_mean=None
# 水平对齐到 E235 的均值（该常量已固化在下行，避免依赖外部文件）
E235_MEAN=126.24783052173914
T=T-(T.mean()-E235_MEAN)
out=Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"result.csv"
with open(out,"w",newline="",encoding="utf-8") as fh:
    fh.write("sample_id,pred_tap_iron,pred_tap_time_len\n")
    for sid,ir,tv in zip(ids,iron,T): fh.write("%s,%s,%.10f\n"%(sid,ir,tv))
h=hashlib.sha256(out.read_bytes()).hexdigest()
print("wrote",out,"sha256",h)