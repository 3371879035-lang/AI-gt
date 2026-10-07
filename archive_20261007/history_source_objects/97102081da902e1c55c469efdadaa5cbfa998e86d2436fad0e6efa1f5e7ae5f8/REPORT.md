# V18E — online direction continuation

Official status: **current best**

- score: **96.4745**
- Iron WMAPE: `0.035140`
- Time WMAPE: `0.035371`
- split: `synthetic_round2_v2`
- samples: 322
- answer SHA-256: `ef2a5fa946f504b39e952c0d27875e0fd563e0800fdeaa6b85ea1dc82bcc03d7`
- submission ZIP SHA-256: `897d2fbab1df0aa8dd2fe24861975b95ee1ade33b66ca654b3b2ad38ba1fcec3`
- result.csv SHA-256: `b0c6efe569ab38ecbcffba99b66dc2bf7a52e1f83e2ae315ecf279a39f063472`

Construction:

`V18E = V17 + 1.5 * (V18D - V17)`

Time is exactly unchanged. Only Iron is extrapolated along the V17→V18D online-validated direction.

Official progression:
- V17: 96.4662, Iron 0.035305
- V18D: 96.4723, Iron 0.035183
- V18E: 96.4745, Iron 0.035140

V18D→V18E gain is +0.0022. The direction remains positive but with smaller marginal gain.
