from pathlib import Path
p=Path(r"D:\AI+钢铁5\复赛提交文档\AIC-2026-53177580-求放过-复赛-张一涵\AIC-2026-53177580-代码工程\e235_warm_expert_train\research\export_requested_e235.py")
t=p.read_text(encoding="utf-8")
old="'train_zip_sha256':sha(BASE/'复赛_train.zip'),'test_zip_sha256':sha(BASE/'复赛_test.zip'),"
new="'train_zip_sha256':sha(Path(data_dir)/'train_samples.csv'),'test_zip_sha256':sha(Path(data_dir)/'test_samples.csv'),"
assert old in t, "未匹配"
t=t.replace(old,new); p.write_text(t,encoding="utf-8"); print("已把官方数据哈希改为直接读取 --data-dir 下的 CSV")
