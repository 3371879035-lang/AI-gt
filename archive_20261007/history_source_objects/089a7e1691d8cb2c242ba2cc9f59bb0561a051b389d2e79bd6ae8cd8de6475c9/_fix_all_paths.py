from pathlib import Path
import json, re, ast
T=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert_train")
# a) 脚本：加 _pkg 解析器 + prepare_oof 内改用它
p=T/"research/export_requested_e235.py"; t=p.read_text(encoding="utf-8")
helper=("WE=ROOT/'data/warm_experts'\n"
        "def _pkg(p):\n"
        "    \"\"\"暖启动清单路径解析：包内相对路径以 data/warm_experts 为基准；兼容旧绝对路径。\"\"\"\n"
        "    p=Path(p)\n"
        "    if p.is_absolute():\n"
        "        parts=list(p.parts)\n"
        "        if 'warm_experts' in parts:\n"
        "            return WE.joinpath(*parts[parts.index('warm_experts')+1:])\n"
        "        return p\n"
        "    return WE/p\n\n"
        "def prepare_oof(")
if "_pkg(p)" not in t:
    t=t.replace("def prepare_oof(",helper,1)
old=("        assert sha(e['checkpoint_path'])==e['checkpoint_sha256']\n"
     "        assert sha(e['metadata_path'])==e['metadata_sha256']\n"
     "        em=read(e['metadata_path']);assert em['fit_idx']==t['fit_idx']\n"
     "        assert sha(kit/'source/distribution.py')==e['source_sha256']==em['source_sha256']\n"
     "        assert em['weights_sha256']==e['checkpoint_sha256']\n"
     "        pools[e['member_id']]=Path(e['checkpoint_path'])")
new=("        cp=_pkg(e['checkpoint_path']);mp=_pkg(e['metadata_path'])\n"
     "        assert sha(cp)==e['checkpoint_sha256']\n"
     "        assert sha(mp)==e['metadata_sha256']\n"
     "        em=read(mp);assert em['fit_idx']==t['fit_idx']\n"
     "        assert sha(kit/'source/distribution.py')==e['source_sha256']==em['source_sha256']\n"
     "        assert em['weights_sha256']==e['checkpoint_sha256']\n"
     "        pools[e['member_id']]=cp")
assert old in t, "prepare_oof 段落未匹配"
t=t.replace(old,new); p.write_text(t,encoding="utf-8"); ast.parse(t); print("a) prepare_oof 已改用 _pkg 解析")
# b) 清理 DEPLOYMENT_FREEZE.json 里的旧绝对路径（该文件只写不读）
for q in list(T.rglob("DEPLOYMENT_FREEZE.json")):
    d=json.loads(q.read_text(encoding="utf-8")); n=0
    def fix(o):
        global n
        if isinstance(o,dict): return {k:fix(v) for k,v in o.items()}
        if isinstance(o,list): return [fix(v) for v in o]
        if isinstance(o,str) and "AI+钢铁2" in o:
            n+=1; return re.sub(r'D:\\\\AI\+钢铁2\\\\research\\\\20261002_until22\\\\','',o)
        return o
    q.write_text(json.dumps(fix(d),ensure_ascii=False,indent=1)+"\n",encoding="utf-8")
    print("b) 已清理 %s（%d 处）"%(q.relative_to(T),n))
# c) job/结果 JSON 里的旧绝对路径 -> 相对
for q in list(T.rglob("*.json")):
    if q.name in ("E235_ARTIFACT_MANIFEST.json","PARAMETER_MANIFEST.json"): continue
    t2=q.read_text(encoding="utf-8")
    if "AI+钢铁2" not in t2: continue
    t2=t2.replace('D:\\\\AI+钢铁2\\\\research\\\\20261002_until22','.')
    q.write_text(t2,encoding="utf-8"); print("c) 已相对化 %s"%q.relative_to(T))
print("\n=== 全包复扫（训练子包内旧研究盘绝对路径） ===")
hits=0
for q in T.rglob("*"):
    if q.is_file() and q.suffix in (".py",".json",".txt",".md"):
        try: txt=q.read_text(encoding="utf-8")
        except Exception: continue
        if "AI+钢铁2" in txt: hits+=1; print("   仍有:",q.relative_to(T))
print("   命中文件数:",hits)
