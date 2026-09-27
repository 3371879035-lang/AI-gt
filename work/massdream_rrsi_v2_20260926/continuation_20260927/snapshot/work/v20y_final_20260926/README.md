# V20Y：96.4786 代码模型复现入口

本目录只复现已经评测的 `V20Y_Iron2p5_V18E_Time`，不进行新搜索，不改变公式。用户提供的官方回执：synthetic_round2_v2、322行、Iron WMAPE 0.035057、Time WMAPE 0.035371、总分96.4786。来源及精确文件指纹见 OFFICIAL_SCORE.json。助手未独立查询排行榜。

## 一、推荐交付方式

下载本目录 `V20Y_96_4786_Code_Model.zip` 并解压。它应包含实际模型 `models/pipeline.joblib`、训练/预测源码、四个官方数据CSV、精确提交、冻结依赖、测试及核验记录。若此ZIP或models还未出现，查看 GitHub Actions 的 `V20Y 96.4786 cold-start and archive` 是否已成功，不要把尚未完成的云端任务称作已验证。

环境：Python 3.13.5；纯CPU。依赖安装完成后，训练与推理均不需要联网或在线模型服务。可用已下载的依赖轮包部署离线环境；本包不附带Python安装器和全部依赖轮包。

```bash
cd V20Y_96_4786_Code_Model
python -m pip install -r requirements.txt
```

### 直接加载已训练模型

```bash
python run.py predict --model-dir models --out-dir reproduced
python run.py verify --generated reproduced/result.csv
```

### 从官方训练CSV重新训练

```bash
python run.py train --data-dir data --model-dir models_retrained
python run.py predict --data-dir data --model-dir models_retrained --out-dir reproduced_retrained
python run.py verify --generated reproduced_retrained/result.csv
```

训练入口只读取两个train CSV，不读取322行测试标签、历史参考预测或官方分数。查询入口通过特征计算结果，不按sample_id查表。所有新输出目录不得已存在，防止覆盖冻结模型或提交。

### 恢复当时提交的精确ZIP

```bash
python run.py restore --out-dir exact_submitted
```

这条命令仅复制已核验的原始提交，不执行模型推理。不能把恢复精确答案文件的成功当成冷训练成功。

### 单元与集成测试

```bash
python -m pytest -q
```

测试包含双目标公式、Time不受V19A Time影响、重复/缺失ID、非有限和非正数、逐ID对齐、模型实际预测、改变样本ID不改变数值、改变输入会改变输出、单样本预测与批次一致，以及精确ZIP读取。

## 二、直接从GitHub仓库运行

成功归档后，本目录也是独立工程。执行上述命令即可。

如果使用的是尚未包含自动生成数据/core/additive的源码提交，在完整git checkout中先运行：

```bash
python work/v20y_final_20260926/assemble.py --repo-root .
```

该命令用 `git show` 从固定提交 `a21e41e6a6006fbc15fb861d6e94e700558ce0d2` 获取祖先与数据，逐项SHA256验证；不会修改原祖先文件。仅下载本目录零散源码、不带完整Git历史时不能使用这一后备组装方式，应下载完整代码模型ZIP。

## 三、精确配方

`I_Y = I_E + 2.5 * (I_A - I_E)`；`T_Y = T_E`。

V19A Iron：`I_A = I_E + 0.15 * (I_newCat - I_oldCat)`。

旧Cat分支：学习 `log(I)-0.35log(T)`，MAE、350棵、深度4、seed42，使用归档的派生特征。新Cat分支：学习 `exp(log(I)-0.35log(T))`，MAE、700棵、深度3，固定42/137/271三种子平均，使用UC特征。预测时用父模型的预测Time还原，不读取真实测试Time。没有另训V19A中未用于V20Y的Time实验分支。

V18E沿用V17祖先、q06袋装IMQ与旧Cat方向的1.5倍组合。V17沿用32次、80%有放回bootstrap、seed891和0.35潜变量重构。V16包含上下压差分解P-spline与跨目标传播；更早的低维样条、残差树和加性核祖先由core/additive完整重训。详情以源代码固定常量为准。

保留历史树组件是复现已得分模型的必要部分，不代表本轮重新给CatBoost搜索预算。V20Y本身属于现有函数的目标级外推与组合，不是新Transformer、历史蒸馏模型或新的结构突破。

## 四、数据与模型边界

当前官方V2有2754条带标签样本，322条测试样本、21数值字段加spout_no。该合成数据版本不要求旧小时/变料表连接；编号、行顺序不代表时间。输入按sample_id一对一对齐，禁止拼入旧版本编号或猜造时间轴。

已冻结模型为joblib格式，只应加载可信来源。请使用requirements.txt中的相同版本。模型依赖Python类定义，因此勿只拷贝joblib而遗漏源码。更换依赖、系统或数值库后必须重新核验，不能仅凭模型能加载就认为结果完全一致。

## 五、复现的两个不同标准

- 精确原提交CSV SHA256：`d6264a891299a8f846cd6e58e026b5ad44fa735f28d27b24391dcaafc25d8852`。
- 精确原提交ZIP SHA256：`e20b9aa7fde0e1719cd7bdb27cf29492a362c1f4f413e52c7133831f5b5c3ee7`。
- 从头训练后，逐ID预测比较采用绝对容差1e-8，不使用“文本SHA必须相同”替代数值比较。本地首轮最大差约2.000888e-10、平均差约4.114912e-11。十位小数舍入边界会导致重训CSV的文本hash不同；不能称冷训练逐字节一致。
- 本地与GitHub云端的独立核验分别记录，CI结果见 audit/CI_NUMERIC_VERIFICATION.json 以及Actions状态；未完成的CI不提前记成功。

## 六、成绩解释与后续交接

V20X为Iron相同、Time外推的失败对照：96.4731，Iron .035057，Time .035482。V20Y恢复原Time，因此较V20X增加.0055；较此前96.4769最高分增加.0017。它是明确的线上小进步，不是已通过本地+.02门槛的大提升。

不能因为三点Iron误差依次下降，就推断2.5右侧一定还能下降。绝对误差沿固定直线是凸分段线性函数，但区间平均下降不决定末端斜率。下一轮不要把3.5或4倍当作已经证明有效。

新的研究不得覆盖本目录。全局冠军只由CURRENT_BEST.json指向。官方汇总分数用于登记版本结果，不当作322条隐藏标签，也不从校验散列恢复答案。

本目录是代码、模型和可执行复现交付。正式赛事作品还需按届时组委会要求核对技术报告格式、参赛信息与上传命名；本说明不代替组委会的最终认可或资格审核。
