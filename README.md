# AI-gt — 当前接手入口

> **当前复赛官方最佳：V18E = 96.4745**  
> Iron WMAPE = `0.035140`；Time WMAPE = `0.035371`。

接手顺序：
1. [CURRENT_BEST.json](CURRENT_BEST.json)
2. [COMPETITION_STATE.md](COMPETITION_STATE.md)
3. [V18E report](work/v18e_direction_1p5x_20260925/REPORT.md)
4. [SUBMISSION_LEDGER.csv](SUBMISSION_LEDGER.csv)
5. [Dream-RSI index](releases/DREAMRSI_INDEX.md)

V18E 精确提交：
- ZIP SHA-256: `897d2fbab1df0aa8dd2fe24861975b95ee1ade33b66ca654b3b2ad38ba1fcec3`
- result.csv SHA-256: `b0c6efe569ab38ecbcffba99b66dc2bf7a52e1f83e2ae315ecf279a39f063472`

V18E construction:

`V18E = V17 + 1.5 * (V18D - V17)`

Time is unchanged.

Current final online probe:

**V18F = V17 + 2.5 * (V18D - V17)**

- status: `probe_unscored`
- ZIP SHA-256: `c41621486f65a50f538dc2b2d599cfdacb0d3748e268ecb84406dffe4581ea89`
- result.csv SHA-256: `0585e2fffb05e382c20a430e555a7f962f28191e69169bb0c5224d140e5a8f90`

New experiments must not overwrite frozen versions. V18F can replace V18E only if its official score is higher.

Historical versions remain in their frozen directories; current facts are defined by `CURRENT_BEST.json`.
