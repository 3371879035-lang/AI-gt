# T2 模型推理与训练复现工程

本工程补齐了 T2 的真实模型推理链。`run.py predict` 只读取模型参数、预处理和输入特征；不读取原提交结果、322 行预测数组或隐藏测试标签。它支持新的样本编号和新的合法输入。

## 运行

使用 Python 3.14.3 与 requirements.txt 记录的依赖版本。先安装依赖，再离线运行：

```powershell
python run.py predict --data-dir data --out output/result.csv --zip
```

从官方训练表重新训练全部组件：

```powershell
python run.py train --data-dir data --model-dir retrained_models --workers 3
python run.py predict --data-dir data --model-dir retrained_models --out retrained_output/result.csv
```

workers 可根据资源调整。每个专家是独立进程、单计算线程。训练固定原始已记录轮数，不重新用测试结果选择轮数。训练入口只读取 train_samples.csv、train_features.csv。推理入口读取 test_samples.csv、test_features.csv，按 sample_id 一对一连接。测试输入不得包含两个目标字段。

本次正确的数据版本是 2754 个训练样本、322 个 `R2S2_TEST_*` 测试样本。不能误用较旧的 `R2S_TEST_*` 测试包。最终结论以本工程的 DATA_PROVENANCE.json 绑定的文件为准。

## 实际配方与历史组装问题

Iron 为完整 V20Y 的预测，包含祖先样条、核、树模型和全局外推。测试时使用模型预测时长重构 Iron，未输入真实测试时长。

纯 MDV2 时长记作 M：`M = 0.75 * V20Y_Time + 0.25 * MDV2_ResidualNetwork_Time`。残差网络固定 360 轮、seed260926，教师 OOF 仅来自训练集，保存了教师模型、预处理和网络参数。

六个 T2 专家都是同一结构的真实网络，记录轮数为：260927→205，260928→140，260931→195，260932→275，260933→290，260934→125。

旧文档称作 MDV2 的数组实际上由 ProductAugmented 结果和重新训练的专家结果反解而来，混入了同一种子不同训练轮数的差值。原 ProductAugmented 的 seed260927 训练 290 轮，T2 的同种子专家为205轮；原导出回执和专家元数据分别保存了这些决定。

真实历史链如下：

```text
P = 0.5*M + 0.25*E260927_290 + 0.25*E260928_140
P 按历史导出精度保留十位小数
B = 2*P - 0.5*(E260927_205 + E260928_140)
T2_Time = 0.5*B + 0.5*mean(六个T2专家)
```

工程显式保留了这条全局模型运算链，并增加了第七个 upstream 网络。它没有通过隐藏标签拟合额外校正，也没有按样本编号查表。不能再把 B 描述为纯 MDV2。

## 核验与边界

VERIFICATION.json 记录真实模型推理和原提交的逐行数值差异、编号改名、输入扰动、重排和单行推理检查。六个原专家可以逐值复现。最终 Iron、Time 的差异仍受浮点运算及历史 CSV 舍入影响，不能称为逐字节一致。正式环境是否接受容差，由组委会决定。

模型目录中的 .pt 是参数和预处理，.joblib 是实际拟合的祖先/教师。仅加载本队可信且哈希核验过的文件。训练说明、源码来源和历史决策均有独立记录。所有官方数据仅用于本赛事，不得公开传播。此包不声称新官方评分，不替代组委会的资格审查。
