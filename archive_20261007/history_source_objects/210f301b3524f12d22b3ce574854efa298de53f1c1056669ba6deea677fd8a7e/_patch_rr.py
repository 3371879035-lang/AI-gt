from pathlib import Path
p=Path(r"D:\AI+钢铁5\复赛提交文档\01_算法代码\time_pipeline\reproduce_result.py")
t=p.read_text(encoding="utf-8")
t=t.replace('''    ap.add_argument("--out", type=Path, default=None)''',
'''    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--data-dir", type=Path, default=None,
                    help="官方数据目录（含 sample_ids.json 与 e235_iron.txt）；默认使用本包 03_数据，若材料未附带数据可指向组委会提供的数据目录")''')
t=t.replace('''    DATA, MODELS = R / "03_数据", R / "02_模型文件"''',
'''    DATA = a.data_dir if a.data_dir else (R / "03_数据")
    MODELS = R / "02_模型文件"''')
t=t.replace('''    ids = json.loads((DATA / "sample_ids.json").read_text(encoding="utf-8"))''',
'''    ids = [str(x) for x in json.loads((DATA / "sample_ids.json").read_text(encoding="utf-8"))]''')
t=t.replace('''    ids = [str(s) for s in ids]\n''','')
p.write_text(t,encoding="utf-8")
print("reproduce_result.py 已支持 --data-dir")
