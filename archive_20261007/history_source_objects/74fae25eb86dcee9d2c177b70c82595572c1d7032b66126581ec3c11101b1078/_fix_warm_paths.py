import json, re
from pathlib import Path
T=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert_train")
# ① 三个 manifest：绝对路径 -> 包内相对路径（正斜杠，跨平台）
for i in (0,1,2):
    p=T/f"research/data/warm_experts/dev{i}/manifest.json"
    t=p.read_text(encoding="utf-8")
    t=re.sub(r'D:\\\\AI\+钢铁2\\\\research\\\\20261002_until22\\\\data\\\\warm_experts\\\\','',t)
    t=t.replace('\\\\','/')
    json.loads(t)  # 校验仍是合法 JSON
    p.write_text(t,encoding="utf-8")
    left=len(re.findall(r'[A-Za-z]:',t))
    print(f"  dev{i}: 剩余绝对路径 {left} 处")
# ② 脚本：加解析器 + 在 prepare_oof 里使用
p=T/"research/export_requested_e235.py"; t=p.read_text(encoding="utf-8")
helper='''WE=ROOT/'data/warm_experts'
def _pkg(p):
    """暖启动清单内的路径解析：包内相对路径以 data/warm_experts 为基准；兼容旧绝对路径。"""
    p=Path(p)
    if p.is_absolute():
        parts=list(p.parts)
        if 'warm_experts' in parts:
            return WE.joinpath(*parts[parts.index('warm_experts')+1:])
        return p
    return WE/p

def prepare_oof('''
assert "def prepare_oof(" in t
t=t.replace("def prepare_oof(",helper,1)
old='''        assert sha(e['checkpoint_path'])==e['checkpoint_sha256']
        assert sha(e['metadata_path'])==e['metadata_sha256']
        em=read(e['metadata_path']);assert em['fit_idx']==t['fit_idx']
        assert em['weights_sha256']==e['checkpoint_sha256']
        pools[e['member_id']]=Path(e['checkpoint_path'])'''
new='''        cp=_pkg(e['checkpoint_path']);mp=_pkg(e['metadata_path'])
        assert sha(cp)==e['checkpoint_sha256']
        assert sha(mp)==e['metadata_sha256']
        em=read(mp);assert em['fit_idx']==t['fit_idx']
        assert em['weights_sha256']==e['checkpoint_sha256']
        pools[e['member_id']]=cp'''
assert old in t, "prepare_oof 内的绝对路径使用未匹配"
t=t.replace(old,new); p.write_text(t,encoding="utf-8")
print("脚本已加入 _pkg 解析器并在 prepare_oof 使用")
import ast; ast.parse(t); print("syntax OK")
