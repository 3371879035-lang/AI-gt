from pathlib import Path
p=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\iron_pipeline\run.py")
t=p.read_text(encoding="utf-8")
old="p.add_argument('--reference',type=Path,default=ROOT.parents[1]/'AIC-2026-53177580-结果文档'/'result.csv')"
new="p.add_argument('--reference',type=Path,required=True)"
if old in t:
    t=t.replace(old,new); p.write_text(t,encoding="utf-8"); print("verify 参数改为必填")
else:
    print("未匹配，当前行:", [l for l in t.splitlines() if "--reference" in l])
