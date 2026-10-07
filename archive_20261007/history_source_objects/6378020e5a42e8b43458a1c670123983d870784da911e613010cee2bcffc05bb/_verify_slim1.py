import hashlib, json
from pathlib import Path
NEW=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵")
OLD=Path(r"D:\AI+钢铁5\材料精简_20261007\执行_20261007_072645UTC\backup\原作品目录")
def h(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def snap(root,sub):
    d=root/sub; return {str(p.relative_to(d)):h(p) for p in d.rglob("*") if p.is_file()}
for sub in ("AIC-2026-53177580-模型文件","AIC-2026-53177580-结果文档"):
    a=snap(NEW,sub); b=snap(OLD,sub)
    same=[k for k in a if k in b and a[k]==b[k]]
    diff=[k for k in a if k in b and a[k]!=b[k]]
    missing=[k for k in a if k not in b]
    print(f"=== {sub} ===")
    print(f"   精简版 {len(a)} 文件 | 原版 {len(b)} 文件")
    print(f"   哈希一致 {len(same)} | 哈希不同 {len(diff)} | 原版没有的 {len(missing)}")
    for k in diff[:5]: print("     DIFF:",k)
    for k in missing[:5]: print("     NEW-ONLY:",k)
    gone=[k for k in b if k not in a]
    print(f"   精简中被删除 {len(gone)} 个：{gone[:6]}")
