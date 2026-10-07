from pathlib import Path
src=Path(r"D:\AI+钢铁5\复赛提交文档\04_复现说明与审计\技术报告_源文本.txt")
t=src.read_text(encoding="utf-8")
rep=[("01_算法代码/iron_pipeline","AIC-2026-53177580-代码工程/iron_pipeline"),
     ("01_算法代码/time_pipeline","AIC-2026-53177580-代码工程/time_pipeline"),
     ("01_算法代码/validate","AIC-2026-53177580-代码工程/validate"),
     ("02_模型文件/iron","AIC-2026-53177580-模型文件/iron"),
     ("02_模型文件/time","AIC-2026-53177580-模型文件/time"),
     ("03_数据/e235_iron.txt","AIC-2026-53177580-模型文件/inputs/e235_iron.txt"),
     ("03_数据/sample_ids.json","AIC-2026-53177580-模型文件/inputs/sample_ids.json"),
     ("03_数据","官方数据目录"),
     ("01_算法代码","AIC-2026-53177580-代码工程"),
     ("02_模型文件","AIC-2026-53177580-模型文件")]
for a,b in rep: t=t.replace(a,b)
lines=t.splitlines()
out=[]
for l in lines:
    if l.startswith("p|结果文件：AIC-2026-53177580_结果文件_result.csv"):
        l=("p|结果文件：AIC-2026-53177580-结果文档/求放过_bf_tap_predict_round2.zip（sha256 a0ce055e 开头）与同目录 result.csv（sha256 bab16175 开头）。"
           "算法代码：AIC-2026-53177580-代码工程（iron_pipeline 铁侧训练/推理、time_pipeline 时间列组装与专家重训、validate 校验）。"
           "模型文件：AIC-2026-53177580-模型文件（iron/pipeline.joblib 与 TRAIN.json、time/ 下 181 专家冻结预测与配方、inputs/ 下冻结铁列与样本 ID 顺序）。"
           "官方数据四表由组委会提供，不随材料附带，运行训练脚本时以 --data-dir 指向即可。")
    out.append(l)
t="\n".join(out)+"\n"
src.write_text(t,encoding="utf-8")
print("报告源文本已更新")
