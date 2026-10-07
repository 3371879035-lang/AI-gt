from pathlib import Path
p=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert_train\research\export_requested_e235.py")
t=p.read_text(encoding="utf-8")
t=t.replace("RELEASE=ROOT/'user_requested_E235'","RELEASE=ROOT/'user_requested_E235'\nDATA_DIR=None")
t=t.replace("def train(resume=False,data_dir=None):","def train(resume=False,data_dir=None):\n    global DATA_DIR\n    DATA_DIR=Path(data_dir).resolve()")
t=t.replace("sha(Path(data_dir)/'train_samples.csv')","sha(DATA_DIR/'train_samples.csv')")
t=t.replace("sha(Path(data_dir)/'test_samples.csv')","sha(DATA_DIR/'test_samples.csv')")
p.write_text(t,encoding="utf-8"); print("已加入模块级 DATA_DIR")
