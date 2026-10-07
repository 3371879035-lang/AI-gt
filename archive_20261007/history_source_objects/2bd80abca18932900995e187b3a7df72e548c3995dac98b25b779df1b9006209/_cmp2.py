import csv, io, zipfile
from pathlib import Path
import numpy as np
K=Path(r'D:\AI+钢铁1\REPRO_KIT_POOL141'); D=Path(r'D:\AI+钢铁1')
def parse(txt): return list(csv.reader(io.StringIO(txt)))[1:]
r=parse(Path(r'D:\AI+钢铁5\_v20y_tmp\result.csv').read_bytes().decode('utf-8-sig'))
off=parse(zipfile.ZipFile(D/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv').decode('utf-8-sig'))
iron_v=np.array([float(x[1]) for x in r]); time_v=np.array([float(x[2]) for x in r])
iron_off=np.array([float(x[1]) for x in off]); time_off=np.array([float(x[2]) for x in off])
e235=np.array([float(x) for x in (K/'inputs'/'e235_iron.txt').read_text(encoding='utf-8').split()])
print("v20y 铁列 vs 官方96.5146铁列 : max|d|=%.3e  完全相同=%s"%(np.abs(iron_v-iron_off).max(),np.allclose(iron_v,iron_off,atol=0,rtol=0)))
print("v20y 铁列文本 == 官方文本   :",[x[1] for x in r]==[x[1] for x in off])
print("e235_iron.txt == 官方铁列   :",np.allclose(e235,iron_off,atol=1e-12))
print("v20y 时间列 vs 官方时间列   : max|d|=%.3f  mean %.6f vs %.6f"%(np.abs(time_v-time_off).max(),time_v.mean(),time_off.mean()))
