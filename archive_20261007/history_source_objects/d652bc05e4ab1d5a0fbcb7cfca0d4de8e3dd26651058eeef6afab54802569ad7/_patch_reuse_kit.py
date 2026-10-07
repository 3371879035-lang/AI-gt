from pathlib import Path
import ast
T=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert_train")
p=T/"research/export_requested_e235.py"; t=p.read_text(encoding="utf-8")
old="    else:\n        shutil.copytree(BASE/'MODEL_REPRODUCTION',kit)\n"
new=("    else:\n"
     "        base_kit=BASE/'MODEL_REPRODUCTION'\n"
     "        if not base_kit.is_dir():\n"
     "            # 复用随包推理包，避免在训练子包里重复一份完整模型副本\n"
     "            base_kit=BASE.parent.parent/'e235_warm_expert'\n"
     "        shutil.copytree(base_kit,kit,ignore=shutil.ignore_patterns('e235_model.joblib'))\n")
assert old in t, "copytree 分支未匹配"
t=t.replace(old,new); p.write_text(t,encoding="utf-8"); ast.parse(t)
print("训练脚本已改为：缺少 baseline_96p513/MODEL_REPRODUCTION 时复用随包 e235_warm_expert（排除已训练模型）")
