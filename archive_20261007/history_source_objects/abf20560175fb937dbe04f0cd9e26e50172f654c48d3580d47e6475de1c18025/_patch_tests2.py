from pathlib import Path
p=Path(r"D:\AI+钢铁5\复赛提交文档\01_算法代码\iron_pipeline\tests\test_contracts.py")
src=p.read_text(encoding="utf-8")
src=src.replace("MAT=R  # 作品根目录","").replace("MAT = R  # 作品根目录","")
if "MAT = ROOT.parents[1]" not in src:
    src=src.replace("def _first(*cands):","MAT = ROOT.parents[1]  # 作品根目录（01_算法代码/iron_pipeline -> 作品根）\n\n\ndef _first(*cands):",1)
p.write_text(src,encoding="utf-8")
print("MAT 定义已加入")
