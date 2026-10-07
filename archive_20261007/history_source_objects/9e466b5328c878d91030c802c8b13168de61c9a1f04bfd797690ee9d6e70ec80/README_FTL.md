# FT-L 实验存档（d=96 / 4 层 / 450 epoch / 8 seed，全 CUDA）

启动 2026-10-05 20:21；iron 三折 OOF 于 20:30 全部产出；time 目标的后继训练进程未完成（日志为空、无 time npy）
——不影响判定：本实验只使用 iron 信号（time 列逐字节沿用官方 96.5146 票）。

## 一、dev 判定（yardstick 3 折 689/688/688，协议与官方一致）

| w | fold0 | fold1 | fold2 | min | mean |
|---|---|---|---|---|---|
| 0.02 | -0.00000 | -0.00001 | +0.00003 | -0.00001 | +0.00001 |
| 0.04 | -0.00001 | -0.00002 | +0.00005 | -0.00002 | +0.00001 |
| 0.06 | -0.00003 | -0.00004 | +0.00007 | -0.00004 | +0.00000 |
| 0.08 | -0.00005 | -0.00006 | +0.00009 | -0.00006 | -0.00001 |
| 0.10 | -0.00008 | -0.00008 | +0.00010 | -0.00008 | -0.00002 |

incumbent 三折 WMAPE: 0.03770, 0.03743, 0.03703

**最优 w=0.02 → min -0.00001 / mean +0.00001（有折为负）**

## 二、与已有家族对比（同一 yardstick 口径）

| 家族 | min | mean | 最优 w | 结论 |
|---|---|---|---|---|
| F2（FT 2seed, 300ep, d64/l3） | +0.00002 | +0.00005 | 0.06 | 进解 |
| F8（FT 8seed, 300ep） | +0.00001 | +0.00003 | 0.04 | 进解 |
| FL（FT 8seed, 450ep, d96/l4） | -0.00001 | +0.00001 | 0.02 | 不进解 |

三家族网格最优：w_F2=0.06 + w_F8=0.02，w_FL=0.00（min +0.00003 / mean +0.00006）

## 三、结论
- FT-L 放大容量/加长训练没有更好折间增益（出现负折）→ 不产生新票；
- 最终提交仍用 求放过_tickets_20261005.zip 里的 DREAMFTX08（最强），并同时提交 DREAMFTT05 / DREAMFTT08。

## 四、产物清单（本目录）
- ftt8.py  5610 bytes  sha256 469435d7bd2cfc478d0b4650632a540e
- fttL.py  5609 bytes  sha256 53aafaa85ba6025ae5e8543c28fd0c9d
- fttL_full.py  2721 bytes  sha256 15d7e72d7d2515762bb191a059dc8dc2
- fttL_shard0.npy  2704 bytes  sha256 95edaf8a6c91ecb6a4e9a39efac74eb9
- fttL_shard1.npy  2704 bytes  sha256 1ae313056d31f14f7e0499e278404918
- fttL_shard2.npy  2704 bytes  sha256 a11f64951ea95f825e286608fb02881c
- fttL_shard3.npy  2704 bytes  sha256 66be7569939abd9f16af63035288562f
- fttsL_iron_f0.npy  5640 bytes  sha256 51785190f36447d3d87c2ed24c834c68
- fttsL_iron_f1.npy  5632 bytes  sha256 4767e05daf56a695dd973417692e651d
- fttsL_iron_f2.npy  5632 bytes  sha256 46f328cf6bb0f26a55de6ec603d9a15c
- nf_fttL_0.log  0 bytes  sha256 e3b0c44298fc1c149afbf4c8996fb924
- nf_fttL_1.log  0 bytes  sha256 e3b0c44298fc1c149afbf4c8996fb924
- nf_fttL_2.log  0 bytes  sha256 e3b0c44298fc1c149afbf4c8996fb924
- nf_fttLfull_0.log  89 bytes  sha256 ce415cefa79f887a28f111831d008e8d
- nf_fttLfull_1.log  89 bytes  sha256 c8703cf5430ec8096aff78dd4b69480f
- nf_fttLfull_2.log  89 bytes  sha256 44a75357a322626e7ba81ebdec1f96dd
- nf_fttLfull_3.log  89 bytes  sha256 316e6069cd1208c832814b0b4a93f8ec
- yardstick.npz  68447 bytes  sha256 7c0681845599b87184633d96ff786b34