from pathlib import Path
p=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert_train\research\export_requested_e235.py")
t=p.read_text(encoding="utf-8")
# 1) BASE 路径：适配本包布局（baseline_96p513 与 research 同级）
t=t.replace("BASE=ROOT.parent.parent/'baseline_96p513'","BASE=ROOT.parent/'baseline_96p513'")
# 2) 官方数据改为从 --data-dir 读取（不再需要 复赛_*.zip，材料不随包携带官方数据）
old="""def extract(kit,kind):
    with zipfile.ZipFile(BASE/f'复赛_{kind}.zip') as z:
        for suffix in ('samples','features'):
            key=f'复赛_{kind}/{kind}_{suffix}'+('(1)' if kind=='test' else '')+'.csv'
            dst=kit/'data'/f'{kind}_{suffix}.csv';dst.parent.mkdir(exist_ok=True)
            dst.write_bytes(z.read(key))"""
new="""def extract(kit,kind,data_dir):
    src=Path(data_dir)
    for suffix in ('samples','features'):
        dst=kit/'data'/f'{kind}_{suffix}.csv';dst.parent.mkdir(exist_ok=True)
        dst.write_bytes((src/f'{kind}_{suffix}.csv').read_bytes())"""
assert old in t, "extract 未匹配"
t=t.replace(old,new)
t=t.replace("def train(resume=False):","def train(resume=False,data_dir=None):")
t=t.replace("    extract(kit,'train');extract(kit,'test')","    extract(kit,'train',data_dir);extract(kit,'test',data_dir)")
t=t.replace("""p=argparse.ArgumentParser();p.add_argument('command',choices=['train']);p.add_argument('--resume',action='store_true');a=p.parse_args();train(a.resume)""",
            """p=argparse.ArgumentParser();p.add_argument('command',choices=['train']);p.add_argument('--resume',action='store_true')
    p.add_argument('--data-dir',type=Path,required=True,help='官方数据目录（含 train_samples.csv / test_features.csv 等四表）')
    a=p.parse_args();train(a.resume,a.data_dir)""")
p.write_text(t,encoding="utf-8")
print("训练脚本已适配：BASE 指向本包 baseline_96p513；官方数据改由 --data-dir 提供")
