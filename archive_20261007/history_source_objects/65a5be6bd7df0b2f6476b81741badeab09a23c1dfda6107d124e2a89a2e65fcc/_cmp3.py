import csv,io
from pathlib import Path
import numpy as np
R=Path(r'D:\AI+钢铁5\复赛提交文档')
r=list(csv.reader((R/'_repro_iron'/'result.csv').open(encoding='utf-8-sig')))[1:]
iron_r=np.array([float(x[1]) for x in r])
iron_o=np.array([float(x) for x in (R/'03_数据'/'e235_iron.txt').read_text(encoding='utf-8').split()])
print("V20Y 铁列重建 vs 提交铁列: max|d|=%.3e  10位小数四舍五入后相同=%s"%(np.abs(iron_r-iron_o).max(),
      all(("%.10f"%a)==("%.10f"%b) for a,b in zip(iron_r,iron_o))))
print("V20Y 官方回执(自述):", __import__('json').loads((R/'04_复现说明与审计'/'iron_pipeline_OFFICIAL_SCORE.json').read_text(encoding='utf-8')))
