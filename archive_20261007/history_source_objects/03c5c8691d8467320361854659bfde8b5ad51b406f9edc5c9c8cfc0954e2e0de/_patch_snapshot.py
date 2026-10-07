from pathlib import Path
p=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert_train\research\export_requested_e235.py")
t=p.read_text(encoding="utf-8")
old="    frozen=Path(original['source_directory'])\n"
new=("    frozen=Path(original['source_directory'])\n"
     "    if not frozen.is_dir():  # 包内快照回退：材料自带原始源码快照，评审机无需旧研究目录\n"
     "        frozen=ROOT.parent/'snapshots'/frozen.name\n"
     "    if not frozen.is_dir(): raise FileNotFoundError('missing packaged source snapshot: '+str(frozen))\n")
assert old in t
t=t.replace(old,new); p.write_text(t,encoding="utf-8")
print("已加入包内快照回退")
import re
abs_paths=[l.strip() for l in t.splitlines() if re.search(r"[A-Za-z]:\\\\|[A-Za-z]:/",l)]
print("脚本中剩余的字面绝对路径:",abs_paths or "无")
