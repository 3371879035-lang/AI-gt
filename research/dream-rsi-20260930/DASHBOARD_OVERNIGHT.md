# Overnight dashboard 2026-09-30 01:39:11

## iron_rs.out.txt
[00:25:54] w=0.7 sel 9/10 (-0.000034) conf 5/5 (-0.000030) gate=True baseline=hgb
[00:25:54] IRON done
[01:38:03] IRON start: bagged RBF-kernel correction on log-residual vs strong baseline; 12x80%%; gate 8/10+5/5
[01:38:59] IRON start: bagged RBF-kernel correction on log-residual vs strong baseline; 12x80%%; gate 8/10+5/5

## time_rs.out.txt
[00:21:07] gen3 done: best sel=+0.0020 conf=+0.0027 | top hashes ['5a33469df70127e5', '7f16a5c7c099511d', '12a4f0decc51ca83']
[00:21:07] gen4 done: best sel=+0.0013 conf=+0.0021 | top hashes ['0b39bb458fa45549', '5a33469df70127e5', '7f16a5c7c099511d']
[00:21:07] gen5 done: best sel=+0.0013 conf=+0.0021 | top hashes ['0b39bb458fa45549', '3460827d9aa7a4f0', '5a33469df70127e5']
[00:21:07] LINE TIME done. best={"key": "{\"nk\": 17, \"pairs\": [[\"upper_press_diff\", \"air_press_ratio\"], [\"upper_press_diff\", \"air_press_ratio\"], [\"upper_press_diff\", \"coke_rate\"]], \"pressure\": true, \"w\": 0.05}", "hash": "0b39bb458fa45549", "mut": {"pressure": true, "pairs": [["upper_press_diff", "air_press_ratio

## iron_ledger.jsonl: 3 evaluated, 3 passed gate; best sel=-0.0000 conf=-0.0000 mut="bagged_rbf_w0.7"

## time_ledger.jsonl: 34 evaluated, 0 passed gate; best sel=+0.0013 conf=+0.0021 mut={"pressure": true, "pairs": [["upper_press_diff", "air_press_ratio"], ["upper_press_diff", "air_press_ratio"], ["upper_press_diff", "coke_rate"]], "nk": 17, "w"
## supervisor 2026-09-30 01:41:35
- iron: alive x1
  last: [01:41:09] w=0.3 sel 9/10 (-0.000015) conf 5/5 (-0.000013) gate=True baseline=hgb
- dream_abs: alive x1
  last: [01:41:33] gen1: 23 evaluated total | best sel=+2.4931 conf=+2.3992 | top ['4393a72187a2048c', '2f72bd264181311c', '2a1278c2f14cc94e']
- dream_sq: alive x1
  last: [01:41:09] gen1: 23 evaluated total | best sel=+2.4374 conf=+2.4199 | top ['4393a72187a2048c', '2f72bd264181311c', '2a1278c2f14cc94e']
- iron_ledger.jsonl: 3 evaluated, 3 passed gate; best sel=-3.43491975628649E-05 conf=-2.99518297350657E-05
- ledger_absolute.jsonl: 23 evaluated, 0 passed gate; best sel=2.493128418527959 conf=2.3991546088980966
- ledger_squared.jsonl: 23 evaluated, 0 passed gate; best sel=2.4374211406204442 conf=2.419924818960962

## supervisor 2026-09-30 01:42:40
- iron: alive x1
  last: [01:41:09] w=0.3 sel 9/10 (-0.000015) conf 5/5 (-0.000013) gate=True baseline=hgb
- dream_abs: alive x1
  last: [01:41:33] gen1: 23 evaluated total | best sel=+2.4931 conf=+2.3992 | top ['4393a72187a2048c', '2f72bd264181311c', '2a1278c2f14cc94e']
- dream_sq: alive x1
  last: [01:41:09] gen1: 23 evaluated total | best sel=+2.4374 conf=+2.4199 | top ['4393a72187a2048c', '2f72bd264181311c', '2a1278c2f14cc94e']
- iron_ledger.jsonl: 3 evaluated, 3 passed gate; best sel=-3.43491975628649E-05 conf=-2.99518297350657E-05
- ledger_absolute.jsonl: 24 evaluated, 0 passed gate; best sel=2.493128418527959 conf=2.3991546088980966
- ledger_squared.jsonl: 25 evaluated, 0 passed gate; best sel=2.4374211406204442 conf=2.419924818960962
- READY marker written (Z:\READY.md)

## switcher 2026-09-30 01:43:40
- dream_abs: 26 evaluated, 0 gate passes, ledger age 78 min
- SWITCH: dream_abs had 0 gate passes after 78 min -> stopped
- dream_sq: 27 evaluated, 0 gate passes, ledger age 77 min
- SWITCH: dream_sq had 0 gate passes after 77 min -> stopped
- NEXT FAMILY LAUNCHED: time_kernel_line.py (bagged RBF correction on Time residual)

## tick 01:45:58
- iron: 6条/6通过 best=-0.00003
- time_kernel: 无ledger
- dream_abs: 26条/0通过 best=2.49313
- dream_sq: 27条/0通过 best=2.43742
- iron_line.py: 已停止
- time_kernel_line.py: 运行中
- dream_loop.py: 已停止

## supervisor 2026-09-30 02:02:41
- iron: DEAD -> restarted (#1)
- dream_abs: DEAD -> restarted (#1)
- dream_sq: DEAD -> restarted (#1)
- iron_ledger.jsonl: 9 evaluated, 9 passed gate; best sel=-3.43491975628649E-05 conf=-2.99518297350657E-05
- ledger_absolute.jsonl: 26 evaluated, 0 passed gate; best sel=2.493128418527959 conf=2.3991546088980966
- ledger_squared.jsonl: 27 evaluated, 0 passed gate; best sel=2.4374211406204442 conf=2.419924818960962
- READY marker written (Z:\READY.md)

## switcher 2026-09-30 02:13:41
- dream_abs: 28 evaluated, 0 gate passes, ledger age 108 min
- dream_sq: 30 evaluated, 0 gate passes, ledger age 107 min

## tick 02:15:40
- iron: 9条/9通过 best=-0.00003
- time_kernel: 3条/0通过 best=0.01861
- dream_abs: 30条/0通过 best=2.49313
- dream_sq: 33条/0通过 best=2.43742
- iron_line.py: 已停止
- time_kernel_line.py: 已停止
- dream_loop.py: 运行中

## supervisor 2026-09-30 02:22:41
- iron: DEAD -> restarted (#1)
- dream_abs: alive x1
  last: [02:14:15] gen1: 29 evaluated total | best sel=+2.4931 conf=+2.3992 | top ['4393a72187a2048c', '6a6d2b2a6e95d432', '2f72bd264181311c']
- dream_sq: alive x1
  last: [02:20:25] gen2: 34 evaluated total | best sel=+2.3629 conf=+2.3799 | top ['6f951b3496a69815', '4393a72187a2048c', '2f72bd264181311c']
- iron_ledger.jsonl: 12 evaluated, 12 passed gate; best sel=-3.43491975628649E-05 conf=-2.99518297350657E-05
- ledger_absolute.jsonl: 33 evaluated, 0 passed gate; best sel=2.493128418527959 conf=2.3991546088980966
- ledger_squared.jsonl: 35 evaluated, 0 passed gate; best sel=2.362912073433127 conf=2.3799123433948397
- READY marker written (Z:\READY.md)

=== 2026-09-30 02:28 模型复盘（本轮唤醒） ===
[falsified] Iron 袋装 RBF 修正在真强父代(V20Y pipeline, 铁 MAE 18.4)上：sel 1/10 & 0/5 (w=0.3) | 0/10 & 0/5 (w=0.5) | 0/10 & 0/5 (w=0.7)，ΔWMAPE 全为负增益(+0.007 ~ +0.130)。
            结论：先前"9/9 通过"是 HGB 代理基线造成的假象 -> 修正族对强父代一律有害。
[falsified] Time 袋装 RBF 残差修正：3 条臂全部 0 通过，最好 +0.0186 s。
[falsified] HGB 独立基模型（absolute/squared loss，30+ 变异）：最好 sel +2.44/+2.49 s，远弱于父代。
[action] 关闭 dream 两条线（无价值，省 CPU）。保留：supervisor + switcher + tick + 插件唤醒链路。
[conclusion] 与官方 V 律一致：T2 已在最优点，任何事后修正/水平扰动都只有下行。唯一未证伪的路径 = 训练全新基模型（结构不同、非修正），且本地无法验证其迁移。

## supervisor 2026-09-30 02:42:42
- iron: DEAD -> restarted (#1)
- dream_abs: DEAD -> restarted (#1)
- dream_sq: DEAD -> restarted (#1)
- iron_ledger.jsonl: 21 evaluated, 12 passed gate; best sel=-3.43491975628649E-05 conf=-2.99518297350657E-05
- ledger_absolute.jsonl: 36 evaluated, 0 passed gate; best sel=2.4924348010999906 conf=2.431669341748016
- ledger_squared.jsonl: 38 evaluated, 0 passed gate; best sel=2.362912073433127 conf=2.3799123433948397
- READY marker written (Z:\READY.md)

## switcher 2026-09-30 02:43:41
- dream_abs: 36 evaluated, 0 gate passes, ledger age 138 min
- dream_sq: 38 evaluated, 0 gate passes, ledger age 137 min

## tick 02:45:15
- iron: 21条/12通过 best=-0.00003
- time_kernel: 3条/0通过 best=0.01861
- dream_abs: 37条/0通过 best=2.46260
- dream_sq: 39条/0通过 best=2.36291
- iron_line.py: 运行中
- time_kernel_line.py: 已停止
- dream_loop.py: 已停止

## supervisor 2026-09-30 02:45:18
- iron: alive x1
  last: [02:42:54] IRON start: bagged RBF-kernel correction on log-residual vs strong baseline; 12x80%%; gate 8/10+5/5
- dream_abs: DEAD -> restarted (#1)
- dream_sq: DEAD -> restarted (#1)
- iron_ledger.jsonl: 21 evaluated, 12 passed gate; best sel=-3.43491975628649E-05 conf=-2.99518297350657E-05
- ledger_absolute.jsonl: 37 evaluated, 0 passed gate; best sel=2.4625958660251643 conf=2.414304596582846
- ledger_squared.jsonl: 39 evaluated, 0 passed gate; best sel=2.362912073433127 conf=2.3799123433948397
- READY marker written (Z:\READY.md)

## supervisor 2026-09-30 02:45:37
- iron: alive x1
  last: [02:45:26] w=0.3 sel 1/10 (+0.000115) conf 0/5 (+0.000086) gate=False baseline=v20y_pipeline
- dream_abs: DEAD -> restarted (#1)
- dream_sq: DEAD -> restarted (#1)
- iron_ledger.jsonl: 21 evaluated, 12 passed gate; best sel=-3.43491975628649E-05 conf=-2.99518297350657E-05
- ledger_absolute.jsonl: 37 evaluated, 0 passed gate; best sel=2.4625958660251643 conf=2.414304596582846
- ledger_squared.jsonl: 39 evaluated, 0 passed gate; best sel=2.362912073433127 conf=2.3799123433948397
- READY marker written (Z:\READY.md)

## supervisor 2026-09-30 02:46:16
- iron: alive x1
  last: [02:45:26] w=0.3 sel 1/10 (+0.000115) conf 0/5 (+0.000086) gate=False baseline=v20y_pipeline
- dream_abs: DEAD -> restarted (#1)
- dream_sq: DEAD -> restarted (#1)
- iron_ledger.jsonl: 21 evaluated, 12 passed gate; best sel=-3.43491975628649E-05 conf=-2.99518297350657E-05
- ledger_absolute.jsonl: 37 evaluated, 0 passed gate; best sel=2.4625958660251643 conf=2.414304596582846
- ledger_squared.jsonl: 40 evaluated, 0 passed gate; best sel=2.362912073433127 conf=2.3799123433948397
- READY marker written (Z:\READY.md)

## 夜间总账（04:30，模型复盘）
本轮新机制（目标重参数化：log-time / quantile0.5）结果：6 个配置全部 sel 0/10、conf 0/10、test 0/10，Δ +0.13~+0.58 s -> 证伪。
门槛工具已修：iron_line.py / time_kernel_line.py 的 gate 现在包含 |level|<0.01s 与 baseline=="v20y_pipeline" 谓词，并把 level 写入 ledger（此前只写在 docstring 里，FLAG A 已修）。
今夜的完整证伪清单：
 1) PC 迭代（三次同权重消融，K=3 vs K=0 差 <=0.0005 s）
 2) RRSI 可靠性加权（三次全负）
 3) 池聚合（无水平中性）官方 3/3 退步
 4) Iron 袋装核修正 vs 真父代（0/6）
 5) Time 袋装核修正（0/3）
 6) HGB/GBM 独立基模型（+2.4 s）
 7) 跨目标 Iron（0/10）
 8) 目标重参数化 log/quantile（0/10，+0.13~+0.58 s）
 9) Dream 两条线（0/30+）
唯一正结果：水平中性的 T2 池增强（三层 10/10+10/10+10/10，Δ -0.0274/-0.0247/-0.0289 s），但未达预登记 S4 幅度门槛（<= -0.05 s）-> 判定为开发信号，不合格，不冻结、不提交。
结论：便宜模型类与事后修正全灭；唯一有正号的方向需要训练新的神经成员（与现有 six-seed/ProductAugmented 同强度），那不属于今晚可安全完成的范围。

## 05:57 模型复盘：a4/a5 空转，已停
- 证据：04:57-05:56 共 ~380 轮，每轮 delta 完全相同（a5 d=(-0.02558,-0.00525,-0.00877)；a4 d=(-0.02613,-0.02332,-0.00533)），pass_id 递增但候选未变 -> 搜索在平台上重复 promote 同一组合，"590 promoted" 是计数灌水，不是新发现。
- 这两个 delta 恰好等于已冻结的 T5_A4_final 的折证据 -> 没有产生任何新信息。
- 处置：两条线已停止（只停我自己的进程，未碰 Codex）。依据："确认一个方向不行就换方向" + 幅度(-0.026 s)本就低于 S4 门槛(-0.05 s)。
- 结论：新成员方向在本实现下没有产出；今夜唯一正号结果仍是水平中性的池增强(-0.027~-0.031 s)，但不过幅度门槛。T2 96.5116 保持。

## 06:0x 接受审计对 a4/a5 父本的自我修正；已写 STOP_A4/STOP_A5；夜间无合格通过项，T2 保持。

## [15:23] AUTO-RELAY: broad training finished; eval done -> best new_k16_a0.3 sel +0.00506 conf +0.00640 test -0.00138 gate=False S4=False
[15:36] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[15:41] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[15:46] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[15:52] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[15:57] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[16:02] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[16:07] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[16:12] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[16:17] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[16:22] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[16:25] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[16:30] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[16:35] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[16:40] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[16:45] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[16:50] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[16:55] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[17:00] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[17:05] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[17:10] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[17:15] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[17:21] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[17:26] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[17:31] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[17:36] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[17:41] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[17:46] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[17:51] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[17:57] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[18:02] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[18:07] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[18:12] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[18:17] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[18:22] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[18:27] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[18:32] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[18:37] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[18:42] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[18:48] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[18:53] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[18:58] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[19:03] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[19:08] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[19:13] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[19:18] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[19:23] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[19:28] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[19:33] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[19:39] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[19:44] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[19:49] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[19:54] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[19:59] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[20:04] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[20:09] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[20:14] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[20:19] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[20:24] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[20:30] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[20:35] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[20:40] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[20:45] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[20:50] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[20:55] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[21:00] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[21:05] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[21:10] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[21:15] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[21:20] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[21:26] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[21:31] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[21:36] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[21:41] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[21:46] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[21:51] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[21:56] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[22:01] CHAIN: eval -> best new_k16_a0.3 sel +0.00559 conf +0.00628 test -0.00101 level-n/a gate=False S4=False (n=4)
[22:01] CHAIN: 22:00 deadline reached; exiting
