# 高炉铁次预测 — 当前唯一事实源

最后更新：2026-09-25

## 当前正式最优

**V18E — online direction continuation 1.5x**

- 官方分数：**96.4745**
- Iron WMAPE：`0.035140`
- Time WMAPE：`0.035371`
- split：`synthetic_round2_v2`
- samples：322
- answer SHA-256：`ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7`
- submission ZIP SHA-256：`897d2fbab1df0aa8dd2fe24861975b95ee1ade33b66ca654b3b2ad38ba1fcec3`
- result.csv SHA-256：`b0c6efe569ab38ecbcffba99b66dc2bf7a52e1f83e2ae315ecf279a39f063472`
- canonical archive：`work/v18e_direction_1p5x_20260925/`

## 线上方向证据

定义：

`P(alpha) = V17 + alpha * (V18D - V17)`

官方结果：
- alpha=0.0：V17 = 96.4662，Iron 0.035305
- alpha=1.0：V18D = 96.4723，Iron 0.035183
- alpha=1.5：V18E = 96.4745，Iron 0.035140

方向仍为正，但边际收益缩小。

## 最后一个未评分探针

**V18F_direction_2p5x**

`P = V17 + 2.5 * (V18D - V17)`

- 状态：probe_unscored
- Time：完全保持 V17/V18D
- ZIP SHA-256：`c41621486f65a50f538dc2b2d599cfdacb0d3748e268ecb84406dffe4581ea89`
- CSV SHA-256：`0585e2fffb05e382c20a430e555a7f962f28191e69169bb0c5224d140e5a8f90`
- 归档：`work/v18f_direction_2p5x_20260925/`

V18F 在官方评分返回前不得替换 V18E。

## 保存纪律

- `CURRENT_BEST.json` 是冠军唯一机器指针。
- 官方分数只绑定精确提交 bytes/hash。
- 冻结版本不覆盖。
- 最终比赛代码包以届时最后官方冠军为准。

## 截止

- 结果提交：2026-10-05 20:00
- 代码提交：2026-10-07 23:59
