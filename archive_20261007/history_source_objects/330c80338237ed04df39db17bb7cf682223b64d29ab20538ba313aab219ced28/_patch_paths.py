from pathlib import Path
N=Path(r"D:\AI+钢铁5\_final_pkg\AIC-2026-53177580-求放过-AI+钢铁-张一涵")
C=N/"AIC-2026-53177580-代码工程"
# --- reproduce_result.py ---
p=C/"time_pipeline/reproduce_result.py"; t=p.read_text(encoding="utf-8")
t=t.replace('    DATA = a.data_dir if a.data_dir else (R / "03_数据")\n    MODELS = R / "02_模型文件"',
            '    MODELS = R / "AIC-2026-53177580-模型文件"\n    INPUTS = MODELS / "inputs"')
t=t.replace('    ids = [str(x) for x in json.loads((DATA / "sample_ids.json").read_text(encoding="utf-8"))]',
            '    ids = [str(x) for x in json.loads((INPUTS / "sample_ids.json").read_text(encoding="utf-8"))]')
t=t.replace('    iron = (DATA / "e235_iron.txt").read_text(encoding="utf-8").split()',
            '    iron = (INPUTS / "e235_iron.txt").read_text(encoding="utf-8").split()')
t=t.replace('    e235_rows = list(csv.reader((MODELS / "time" / "e235_time_package_result.csv").open(encoding="utf-8-sig")))',
            '    e235_rows = list(csv.reader((MODELS / "time" / "e235_time_package_result.csv").open(encoding="utf-8-sig")))')
t=t.replace('MODELS = R / "02_模型文件"','MODELS = R / "AIC-2026-53177580-模型文件"')
p.write_text(t,encoding="utf-8")
# --- validate_submission.py ---
p=C/"validate/validate_submission.py"; t=p.read_text(encoding="utf-8")
t=t.replace('DATA = R / "03_数据"','MODELS = R / "AIC-2026-53177580-模型文件"\nINPUTS = MODELS / "inputs"')
t=t.replace('json.loads((DATA / "sample_ids.json").read_text(encoding="utf-8"))','json.loads((INPUTS / "sample_ids.json").read_text(encoding="utf-8"))')
t=t.replace('(DATA / "e235_iron.txt").read_text(encoding="utf-8").split()','(INPUTS / "e235_iron.txt").read_text(encoding="utf-8").split()')
t=t.replace('_ = load(DATA / "e235_iron.txt") if False else (None, None)','')
p.write_text(t,encoding="utf-8")
# --- verify_cold_end_to_end.py / verify_full_scratch.py ---
for name in ("validate/verify_cold_end_to_end.py","validate/verify_full_scratch.py"):
    p=C/name; t=p.read_text(encoding="utf-8")
    t=t.replace('ROOT / "03_数据" / "sample_ids.json"','ROOT / "AIC-2026-53177580-模型文件" / "inputs" / "sample_ids.json"')
    t=t.replace('(ROOT / "03_数据" / "e235_iron.txt")','(ROOT / "AIC-2026-53177580-模型文件" / "inputs" / "e235_iron.txt")')
    t=t.replace('ROOT / "02_模型文件" / "time"','ROOT / "AIC-2026-53177580-模型文件" / "time"')
    t=t.replace('(MAT / "03_数据" / "sample_ids.json")','(MAT / "AIC-2026-53177580-模型文件" / "inputs" / "sample_ids.json")')
    t=t.replace('(MAT / "02_模型文件" / "time")','(MAT / "AIC-2026-53177580-模型文件" / "time")')
    t=t.replace('TIME = MAT / "02_模型文件" / "time"','TIME = MAT / "AIC-2026-53177580-模型文件" / "time"')
    p.write_text(t,encoding="utf-8")
# 重训脚本内的默认路径
p=C/"time_pipeline/重训专家/train_time_expert.py"; t=p.read_text(encoding="utf-8")
t=t.replace('HERE.parents[2] / "03_数据"','HERE.parents[2] / "03_数据"')
p.write_text(t,encoding="utf-8")
print("路径已适配精简结构")
