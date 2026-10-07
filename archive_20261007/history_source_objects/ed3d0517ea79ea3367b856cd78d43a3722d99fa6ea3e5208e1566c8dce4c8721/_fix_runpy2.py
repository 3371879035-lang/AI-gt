from pathlib import Path
p=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\iron_pipeline\run.py")
t=p.read_text(encoding="utf-8")
t=t.replace("""    p=sp.add_parser('verify');p.add_argument('--generated',type=Path,required=True)
    p.add_argument('--reference',type=Path,required=True)
    p.add_argument('--output',type=Path)
""","")
old="""    elif args.cmd=='verify':
        r=m.compare(m.read_rows(args.reference),m.read_rows(args.generated))
        r['generated_sha256']=m.digest(args.generated);r['reference_sha256']=m.digest(args.reference)
        r['byte_identical']=args.generated.read_bytes()==args.reference.read_bytes()
        if args.output:m.write_json(args.output,r)
"""
assert old in t
t=t.replace(old,"")
p.write_text(t,encoding="utf-8")
print("已移除 verify 子命令；现只保留 train/predict")
print(t)
