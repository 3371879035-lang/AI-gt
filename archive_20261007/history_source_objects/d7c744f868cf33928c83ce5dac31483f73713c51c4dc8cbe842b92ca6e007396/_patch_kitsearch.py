from pathlib import Path
import ast
N=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵")
T=N/"AIC-2026-53177580-代码工程/e235_warm_expert_train"
# ① 训练脚本：多候选搜索基座 kit
p=T/"research/export_requested_e235.py"; t=p.read_text(encoding="utf-8")
old=("        base_kit=BASE/'MODEL_REPRODUCTION'\n"
     "        if not base_kit.is_dir():\n"
     "            # 复用随包推理包，避免在训练子包里重复一份完整模型副本\n"
     "            base_kit=BASE.parent.parent/'e235_warm_expert'\n"
     "        shutil.copytree(base_kit,kit,ignore=shutil.ignore_patterns('e235_model.joblib'))\n")
new=("        base_kit=BASE/'MODEL_REPRODUCTION'\n"
     "        if not base_kit.is_dir():\n"
     "            # 复用随包推理包，避免在训练子包里重复一份完整模型副本（多候选路径，适配被复制到工作目录的情形）\n"
     "            cands=[BASE.parent/'e235_warm_expert',BASE.parent.parent/'e235_warm_expert',\n"
     "                   ROOT.parent/'e235_warm_expert',ROOT.parent.parent/'e235_warm_expert']\n"
     "            base_kit=next((c for c in cands if c.is_dir()),None)\n"
     "            if base_kit is None: raise FileNotFoundError('missing base kit (e235_warm_expert)')\n"
     "        shutil.copytree(base_kit,kit,ignore=shutil.ignore_patterns('e235_model.joblib'))\n")
assert old in t, "训练脚本分支未匹配"
t=t.replace(old,new); p.write_text(t,encoding="utf-8"); ast.parse(t); print("① 训练脚本已改为多候选搜索")
# ② 全链入口：复制训练子包时一并提供推理包
q=N/"AIC-2026-53177580-代码工程/reproduce_end_to_end.py"; s=q.read_text(encoding="utf-8")
old2=('        train_copy = a.work / "e235_train"\n'
      '        if not train_copy.exists():\n'
      '            import shutil; shutil.copytree(HERE / "e235_warm_expert_train", train_copy)\n')
new2=('        train_copy = a.work / "e235_train"\n'
      '        if not train_copy.exists():\n'
      '            import shutil; shutil.copytree(HERE / "e235_warm_expert_train", train_copy)\n'
      '            shutil.copytree(HERE / "e235_warm_expert", a.work / "e235_warm_expert",\n'
      '                            ignore=shutil.ignore_patterns("e235_model.joblib"))\n')
assert old2 in s, "全链入口复制段未匹配"
s=s.replace(old2,new2); q.write_text(s,encoding="utf-8"); ast.parse(s); print("② 全链入口已一并复制推理包")
