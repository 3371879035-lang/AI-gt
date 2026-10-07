# Dream-RSI × RRSI-v2 Round2 V6 — latent-joint candidate

Parent official best: **V3 = 96.3723**.

## Frozen design

- Time is inherited **exactly** from V3.
- Iron is a conservative diversity blend:
  - 75% V3 Iron
  - 25% latent-joint Iron
- Latent target:
  `z = log(tap_iron) - 0.35 * log(tap_time_len)`
- The latent branch predicts `z` from the union of the V3 Iron and Time feature sets with a 3-seed CatBoost ensemble (`42,137,271`), then reconstructs Iron with V3's predicted Time.
- No V4/V5 mechanism is included.

## Local evidence

The 25% blend was selected early and then held fixed.

Across the original 12 fixed IID board splits it improved V3 Iron on **12/12** splits:
- mean score contribution: about `+0.0101`
- worst split: about `+0.0025`

Across 6 additional IID audit splits it improved on **5/6**:
- the single negative audit was only about `-0.00056` score
- the other five were roughly `+0.010 to +0.013`

This candidate is intentionally a low-weight diversity branch rather than a replacement model.

## Frozen artifacts

- result CSV SHA-256: `c870939929ca81eb393ab8c7837eb3bc0cfeafaac1a28d32d5d3a655bcd424f0`
- submission ZIP SHA-256: `60e42463fd2730f2881435944ffdb78ea83c63d9707d3987a6a31ce7cb876455`
- mean absolute Iron change vs V3: `0.9079727` tons
- max absolute Iron change vs V3: `5.3453295` tons
- Time max absolute change vs V3: `0`

Status at freeze time: **candidate / not yet scored**.

Do not overwrite this folder.
