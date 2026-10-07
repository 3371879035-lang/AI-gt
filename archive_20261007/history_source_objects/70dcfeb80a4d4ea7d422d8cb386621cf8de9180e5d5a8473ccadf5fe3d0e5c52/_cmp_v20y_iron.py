import csv, io, zipfile, hashlib
from pathlib import Path
import numpy as np
K=Path(r'D:\AI+钢铁1\REPRO_KIT_POOL141'); D=Path(r'D:\AI+钢铁1')
v20=Path(r'D:\AI+钢铁5\_v20y_tmp\result.csv')
def rows(p): return list(csv.reader(io.StringIO(Path(p).read_bytes().decode('utf-8-sig'))))[1:]
r=rows(v20)
iron_v=np.array([float(x[1]) for x in r]); time_v=np.array([float(x[2]) for x in r])
e235_iron=np.array([float(x) for x in (K/'inputs'/'e235_iron.txt').read_text(encoding='utf-8').split()])
off=rows(zipfile.ZipFile(D/'求放过_E235xmed18130_bf_tap_predict_round2.zip').read('result.csv'))
iron_off=np.array([float(x[1]) for x in off]); time_off=np.array([float(x[2]) for x in off])
print("v20y 输出铁列 vs 官方96.5146铁列: max|d|=%.3e rms=%.3e 相同=%s"%(np.abs(iron_v-e235_iron).max(),np.sqrt(((iron_v-e235_iron)**2).mean()),np.allclose(iron_v,e235_iron)))
print("v20y 输出时间列 vs 官方96.5146时间列: max|d|=%.3f mean %.6f vs %.6f"%(np.abs(time_v-time_off).max(),time_v.mean(),time_off.mean()))
print("v20y 官方自述: iron WMAPE 0.035057 / time 0.0355371 / 总分 96.4786")
print("本队最高分 96.5146 = 同一 iron 列 + E235xmed18130 时间列")
# iron 文本格式对比
s_v=[x[1] for x in r]; s_off=[x[1] for x in off]
print("铁列文本逐行相同:",s_v==s_off)
print("示例 v20y:",s_v[:2]," 官方:",s_off[:2])
