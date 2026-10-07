import json,hashlib,os
from pathlib import Path
Z=Path("Z:/"); OUT=Z/"research"/"dream_rsi_v7"
m=json.loads((OUT/"PROVENANCE_141.json").read_text(encoding="utf-8"))
m["regeneration_recipe"]=[
 "cfgpool/<tag>__<seed>__<fold>.npz + pred_<tag>_<seed>_full.npz:  python Z:\\driver\\train_cfg.py <tag> <seed>",
 "xpool/<tag>__<seed>__<fold>.npz  + pred_<tag>_<seed>_full.npz :  python Z:\\driver\\train_x.py  <tag> <seed>",
 "config dictionaries: train_cfg.py CFG={c1..c14,d1..d6,e1..e6,o1}; train_x.py CFG={x1..x8}",
 "recipe base: D:\\AI+钢铁\\...\\code\\recipe.json ; model code: Z:\\driver\\distribution_x.py",
 "seeds in filenames; fold arrays store selected epochs; full refits do NOT store epochs (gap)"]
m["verification"]={"manifest_sha256":None}
p=OUT/"PROVENANCE_141.json"; p.write_text(json.dumps(m,ensure_ascii=False,indent=1),encoding="utf-8")
h=hashlib.sha256(p.read_bytes()).hexdigest(); m["verification"]["manifest_sha256"]=h
p.write_text(json.dumps(m,ensure_ascii=False,indent=1),encoding="utf-8")
md=["# 141 全量预测缓存 —— 溯源清单（重建版）","",
 "**状态**：`RECONSTRUCTED BY FAMILY, NOT RECORDED AT GENERATION TIME`","",
 f"- 成员数：{len(m['members'])}（cfgpool 117 + xpool 24）",
 f"- 生成器：cfgpool -> train_cfg.py（CFG c1..c14/d1..d6/e1..e6/o1，写在脚本里）；xpool -> train_x.py（x1..x8）",
 "- 输入（已记录 sha256）：train_features.csv 9d8e243379b2 / train_samples.csv 1af35e31acb9 / test_features.csv 45042c24cfe8 / test_samples.csv 0f90e5f017d4",
 "- 依赖版本（当前环境）：numpy 2.4.2 / torch 2.11.0+cpu / sklearn 1.8.0 / catboost 1.2.10 / lightgbm 4.7.0",
 "- 每个成员：full_pred 路径 + sha256 + mtime + 三个折文件路径/sha256（见 JSON）","",
 "## 仍存在的缺口（如实标注）",
 "1. 生成时的脚本/git 修订号未记录（只能按族推断到脚本级）",
 "2. 全量 refit 的 selected epochs 未保存（只有折文件存了 epochs）",
 "3. 除种子外的环境随机性（torch/numpy 全局 RNG）未记录",
 "4. 每个成员相对族默认配置的差异未逐条记录（cfg/x 的配置在脚本字典里，可按 tag 复现）","",
 "## 复现命令",
 "```","python Z:\\driver\\train_cfg.py <tag> <seed>   # cfgpool 成员","python Z:\\driver\\train_x.py  <tag> <seed>   # xpool 成员","```",
 f"清单 sha256：`{hashlib.sha256(p.read_bytes()).hexdigest()}`"]
(OUT/"PROVENANCE_141.md").write_text("\n".join(md),encoding="utf-8")
print("wrote PROVENANCE_141.json (%.0f KB) + PROVENANCE_141.md"%(p.stat().st_size/1024))
print("manifest sha256:",hashlib.sha256(p.read_bytes()).hexdigest())