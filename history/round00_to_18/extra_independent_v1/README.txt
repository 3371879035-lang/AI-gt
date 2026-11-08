半决赛独立探索候选 V1 — 未提交，2026-10-31

结果：未证明达到96.6。隐藏测试标签不可见，不能保证线上分数。
不能把用户已有96.49与本地交叉验证直接比较；未使用用户旧代码。

已验证内部表现（官方WMAPE公式）：
五折seed8675309：原HGB95.57998，子集CatBoost96.05972，ANOVA96.03355，固定等权融合96.15526。
五折seed20261031：子集CatBoost96.05471，ANOVA96.01148，固定等权融合96.13769。
两次都是公开训练集内部验证，配置/特征筛选使用过公开训练集；不是嵌套验证、未触碰终测或平台成绩。
第二折种子验证固定配置和50:50权重，没有重新挑权重。两次五折分数不是置信区间。

方法：
目标一：11特征CatBoost，depth3、RMSE；目标二：8特征CatBoost，depth4、MAE。
均4000iterations，learning_rate0.025，L2=5，seed42，CPU2threads。
另一路为训练折内StandardScaler+ANOVA核岭回归；配置见kernel_model.py。
两路预测固定各50%，最后仅统一截断至非负。
所有输入特征显式列名白名单；sample_id仅关联和导出；不使用行号/时间伪信号、外部数据/模型或手工逐行修正。

文件：
result.csv：使用全部2754训练样本重训，对548隐藏标签测试行的预测。
submission_unsubmitted.zip：只包含根目录result.csv，可供用户自行评估；本次未向平台提交。
artifact_validation.json：ID、数值、ZIP和CSV SHA256验证。
validation_scores.json：两次同折比较的原始指标和限制。
predict.py、cat_model.py、kernel_model.py：最终可复现源码。
verify_cat.py：第二种子CatBoost五折验证。

复现（Python3.11或更新、足够可用内存，CPU）：
python -m pip install -r requirements.txt
python predict.py --data-dir /path/to/official/data --out-dir /path/to/output
官方数据根目录应有train/和test/。不依赖样本行顺序，按sample_id一对一合并。
当前源码也支持使用competition/vendor中的已安装CatBoost；新环境直接pip安装即可。
搜索记录位于competition/experiments/boost_search.py、boost_refine.py及对应JSON/log。

交付包说明：
independent_candidate_v1.zip是代码与结果的外层资料包，不能直接上传比赛。
比赛格式的内层文件是submission_unsubmitted.zip，其根目录只有result.csv。
已在独立输出目录再次完整训练及预测，两次result.csv逐字节完全一致（SHA256见验证JSON）。
