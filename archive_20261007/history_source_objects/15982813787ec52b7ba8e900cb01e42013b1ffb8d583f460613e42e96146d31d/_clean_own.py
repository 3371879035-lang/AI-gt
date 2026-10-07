from pathlib import Path
N=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵")
# 1) 我方 v20y_model.py 文档字符串去掉旧成绩
p=N/"AIC-2026-53177580-代码工程/iron_pipeline/v20y_model.py"; t=p.read_text(encoding="utf-8")
t=t.replace('"""Frozen V20Y 96.4786 predictor.','"""Frozen V20Y iron predictor.')
p.write_text(t,encoding="utf-8"); print("已清理 v20y_model.py 文档字符串")
# 2) 重训专家 README 的旧路径
p=N/"AIC-2026-53177580-代码工程/time_pipeline/重训专家/README_重训专家.md"; t=p.read_text(encoding="utf-8")
t=t.replace("# 默认: 数据 ../../03_数据，输出 ../../_retrain_all/","# 默认: 数据 <作品根>/../官方数据（可用 --data-dir 指定），输出 <作品根>/_retrain_all/")
p.write_text(t,encoding="utf-8"); print("已修正重训 README")
# 3) 测试脚本里的旧目录名回退项
p=N/"AIC-2026-53177580-代码工程/iron_pipeline/tests/test_contracts.py"; t=p.read_text(encoding="utf-8")
t=t.replace("DATA_DIR   = _first(ROOT/'data', MAT/'官方数据', MAT/'官方数据目录', MAT/'03_数据')",
            "DATA_DIR   = _first(ROOT/'data', MAT/'官方数据', MAT/'官方数据目录')")
t=t.replace("AUDIT_DIR  = _first(ROOT/'audit', MAT/'04_复现说明与审计')  # 精简版材料不包含该目录",
            "AUDIT_DIR  = _first(ROOT/'audit')  # 精简版材料不包含审计目录")
p.write_text(t,encoding="utf-8"); print("已清理测试脚本旧路径")
