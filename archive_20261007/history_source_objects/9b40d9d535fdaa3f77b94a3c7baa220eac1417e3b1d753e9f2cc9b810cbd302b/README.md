# 复赛作品材料 — 求放过（最高分版本：96.5146）

## 1. 最高分对应的结果文档
`01_result/求放过_E235xmed18130_bf_tap_predict_round2.zip`
- zip sha256 : 待补（见 VALIDATION.txt）
- 内含唯一 `result.csv`（322 行，表头 `sample_id,pred_tap_iron,pred_tap_time_len`，id 顺序=官方测试顺序）
- 官方回执：iron WMAPE 0.035057 / time WMAPE 0.034651 → **总分 96.5146**

### 这一版怎么来的（两列说明）
- **铁列**：与之前官方得分 96.5136 的那一列**逐字节相同**。该列由本队自训的 w07 管线产出（`03_weights_inputs/E235_MODEL_REPRODUCTION`，离线可重跑，运行期禁用网络）。
- **时间列**：`0.70 × E235时间列 + 0.30 × 自研181专家池中位数`，再整体水平对齐到部署常数 `126.24783052173914`（= 预测列均值，无标签）。
  - 181 个专家 = 141 个（`REPRO_KIT_POOL141`，键值钉死）+ 40 个（`poolT_seeds_500001-500040`，seed 500001..500040）。
  - 全部由 `distribution_x.py` + 钉死配方在**官方训练数据上从零训练**，无任何外部预训练权重。

## 2. 复现步骤（端到端）
```bash
# (a) 铁列 + E235 时间列：离线重跑官方套件（断网、manifest 校验）
python 02_scripts/E235_MODEL_REPRODUCTION/run_requested_e235.py --out repro_e235
#   -> 产出 result.csv，其 sha256 应等于官方回执记录的 0208ac203b37fc23c09905620287097567e9c78e555d4c6b0eb13d61c8c4c52c

# (b) 181 专家池：重训（141 个用 REPRO_KIT_POOL141/code；40 个用 distribution_x.py + inner_fraction=0.3）
#     分别产出 322 行测试预测；中位数聚合

# (c) 组装
python 02_scripts/build_e235blend.py 0.30 E235xmed18130
#   -> 写入 result.csv 并打包 zip；与本目录 01_result 内文件哈希一致
```

## 3. 合规声明
- **未使用任何外部预训练权重**（无 TabPFN/TabICL/TabDPT/HF 权重进入最高分版本）。
- 训练仅用官方 `train_features.csv` / `train_samples.csv`；推理仅用官方 `test_features.csv` / `test_samples.csv`（测试集不含标签列）。
- **无未来数据**：本机全盘不存在任何 322 行真值文件；对齐常数与权重全部来自预测列统计量。
- **无联网**：E235 复现脚本运行期把 socket 打桩为抛错。
- **无手工逐行改数**：模型输出 → 固定权重混合 → 统一水平对齐 → 定点写出，两次独立构建哈希一致。
- 详见 `04_docs/AUDIT_NO_FUTURE_DATA.md`。

## 4. 目录
- `01_result/` 最高分结果文档（+ 两个零外部权重备选版）
- `02_scripts/` 全部训练/组装/验证脚本 + E235 三折真基准（`E235_DEV_YARDSTICK`）
- `03_weights_inputs/` 钉死的输入与权重（141 池、40 池、E235 套件、TabPFN full 列仅作备选）
- `04_docs/` 审计、回执记录、决策文档