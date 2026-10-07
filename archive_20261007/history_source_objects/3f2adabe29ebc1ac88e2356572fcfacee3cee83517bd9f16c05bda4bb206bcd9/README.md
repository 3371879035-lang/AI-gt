# 求放过 · 2026-10-05 提交票包（第二轮 round2）

## 一、票清单（官方按最高分计，多投零风险）

| 票 | iron 列构造 | dev 证据 min/mean 增益(3折) | max abs(delta) | zip sha256 |
|---|---|---|---|---|
| DREAMFTX08 | 0.92*inc + 0.06*shift(FT 2seed) + 0.02*shift(FT 8seed) | +0.00003 / +0.00006 | 4.31 | 03bbbf2416475f9e28f0445ac2fffe99961f83175d945ec3b3d5ea26f118f9db |
| DREAMFTT05 | 0.95*inc + 0.05*shift(FT 2seed) | +0.00002 / +0.00004 | 2.91 | ed49bb0c874275fb2ba08e275013cbea95231beeceb994621508af11fdd7e85f |
| DREAMFTT08 | 0.95*inc + 0.05*shift(FT 8seed) | +0.00001 / +0.00004 | 2.04 | 8fa51547b2bc1e382b7fbe654387c03c6c56405143df4985feb9a9ae753f21c4 |
| DREAMCAT05 | 0.95*inc + 0.05*CatBoost(MAE,+ratio) | -0.00001 / 0.00000 | 1.71 | 1d9ee3b35062ffd76343da4cabb9b6fea7c5c24e0dc6f45fcf2a053b40ba9ff8 |
| DREAMLGB05 | 0.95*inc + 0.05*LightGBM(L1,+all) | -0.00002 / -0.00001 | 2.72 | c71e7576b159d321be3a41c12ce0ecf24c95377849af5a2ee68425084bd343db |

- inc = 官方已判分 96.5146 那张票的铁次列（inputs/e235_iron.txt，与该票 result.csv 第 2 列逐位相同，已验证）。
- 所有票的 time 列与 96.5146 票逐字节一致（np.array_equal 已验证）。
- shift(p) = p - (p.mean() - inc.mean())：只用预测列自身均值与官方铁次列均值做整体平移，不使用任何标签或测试集真实值。

## 二、逐项复核（本地 val5.py / 云端 blend3.py）
- 322 行，id 顺序与官方 test_features 完全一致；
- 全部有限、全部大于 0；
- 每张票独立构建两次，zip sha256 相同（确定性）；
- time 列与 96.5146 票逐字节相同；
- dev 增益由 yardstick 3 折（689/688/688 行）算出，协议与官方一致，每折单独给增益，报 min 与 mean。

## 三、合规声明（逐条）
1. 仅用第二轮训练集（train_features.csv + train_samples.csv，2754 行）训练；从未读取或落盘初赛/round1 数据（云端 data/ 只有 6 个文件，逐个 md5 记录）。
2. 无未来信息：测试集只用 test_features.csv + test_samples.csv（均无标签列，已核表头）；dev 评估用 yardstick.npz 的标签抽查 50 行与训练集标签完全一致（即只来自第二轮训练集）。
3. 自训练、随机初始化：FT-Transformer / CatBoost / LightGBM 均在脚本内从随机初始化训练（torch.manual_seed），不加载任何外部预训练权重；load_state_dict 仅用于自训练内部 EMA/早停。
4. 无联网调用：全仓无 requests/urllib/http/openai/api_key。
5. 无逐行人肉编辑：全部由 build3ftt*.py 脚本生成，val5.py 校验。
6. 输出格式 322 行，列名 sample_id,pred_tap_iron,pred_tap_time_len；失败票不影响最高分。

## 四、复现命令
python build3ftt.py        # DREAMFTT05
python build3ftt8.py DREAMFTT08 0.05 4
python build3fttx.py       # DREAMFTX08（需要 fttfull_pred.npy + ftt8_shard0..3.npy）
python val5.py             # 逐项校验
## 五、最后一批实验结论（20:33）
- FT-L（d=96、4 层、450 epoch、8 seed，OOF 三折并行 + 4 分片全量）已跑完：
  dev 单家族 min -0.00001 / mean +0.00001（w=0.02），**低于 F2/F8**；
  三家族网格最优解里 w_FL=0.00（仍为 F2 0.06 + F8 0.02，min +0.00003 / mean +0.00006）。
  → **不产生新票，DREAMFTX08 仍是最强票**。
- 推荐提交顺序：1) DREAMFTX08  2) DREAMFTT05  3) DREAMFTT08  （官方按最高分计，全交零风险）
- 云端全部产物（2608 个文件：脚本/日志/全部 npy/审计）已归档至 D:\AI+钢铁5\kit_from_cloud\kit\ ，
  打包件 D:\AI+钢铁5\kit_full.tar.gz（sha256 C8971338F5E368F53051C35170BE18E59CBA5835E1967DEDC02CF1E9A777A8F4）。
