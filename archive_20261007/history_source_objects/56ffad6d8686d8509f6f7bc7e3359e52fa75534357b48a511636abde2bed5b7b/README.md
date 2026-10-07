# 钢铁2 22点探索候选

四个ZIP均仅含322行result.csv，使用官方V2编号。按现有重复开发集证据的探索顺序为C063_Bilinear、C062_Attention、C064_AttentionPC、C093_TargetScoreTangent。全部属于弱探索票，没有证明能超过官方96.513。原最高分文件保留。

C063两seed六fold开发均值约+0.000988分，历史确认两seed−0.000934847和0。C062、C064开发均值约+0.00018/+0.00016分；C093三fold均值+0.0000494分，分别+0.0001535/0/−0.0000054，未追加历史确认。不能把这些很小的本地效应视为可靠收益，也不以官方分作本地父比较。

前三个adapter继承官方训练数据训练的pool_base_260975，冻结专家身体，学习新增交互；epoch10/30/30来自原开发内部selection中位数。C093在相同冻结身体上，用仅训练标签的LAD梯度得分选择8个head导数坐标，并精确LAD拟合；全量启用决策由原三内部selection [1,0,1]中位数冻结，未调正则、维数或测试均值。全量拟合仅2754官方训练行；原W07父训练OOF校准保持，新子模型没有额外平移。

MODEL_REPRODUCTION是前三个冻结推理套件，TANGENT_MODEL_REPRODUCTION是第四个独立套件。每个CSV均经独立新进程推理核对哈希一致；原父推理也与96.513原件一致。套件证明已交付模型推理可复现，不能将其说成本次已完成整个基础T2冷重训或已获赛事方认可。

```powershell
& 'D:\python\python.exe' -X utf8 -B 'D:\AI+钢铁2\releases\steel2_20261001_22\MODEL_REPRODUCTION\deploy_exploration.py' infer --kit 'D:\AI+钢铁2\releases\steel2_20261001_22\MODEL_REPRODUCTION' --out 'D:\AI+钢铁2\releases\steel2_20261001_22\fresh_packages'
& 'D:\python\python.exe' -X utf8 -B 'D:\AI+钢铁2\releases\steel2_20261001_22\TANGENT_MODEL_REPRODUCTION\deploy_tangent_exploration.py' infer --kit 'D:\AI+钢铁2\releases\steel2_20261001_22\TANGENT_MODEL_REPRODUCTION' --out 'D:\AI+钢铁2\releases\steel2_20261001_22\fresh_tangent'
```

包路径和CSV/ZIP哈希见DELIVERY_INDEX.json。完整记录在D:\AI+钢铁2\research\20261001_until20。历史开发/确认重复使用，不称新留出；禁止将全量部署权重用于验证teacher。没有自动上传比赛。
