# CTES/DPSR direct-head reflection — 2026-10-05

Run `D:\AI+钢铁4\research\overnight_cpu_20261005\gpu_ctes_dream_v1_runs\runs\run_20261005_125259` completed at 12:54 and is **research-only; no candidate ZIP**.

The policy exhausted four complete segments on each outer fold. No segment was dual-positive, and the frozen outer gains were negative on both targets:

- dev0: iron `-0.011543311`, time `-0.022145860`
- dev1: iron `-0.147804839`, time `-0.117788933`
- dev2: iron `-0.019941292`, time `-0.020864122`

Dev1 had especially heavy prediction tails; its candidate WMAPE rose to `0.185230196` iron and `0.153326079` time against parent `0.037425356` and `0.035537146`.

## Why it failed

The executed runner used E235/V20Y parent outputs as input features but trained an unconstrained direct log-target head and exponentiated it. It did not add a fold-local parent log center or constrain the change around the parent. That makes scale errors multiplicative. The result rejects this direct-head branch; it does not reject the fit-local expert-token representation itself.

## Decision

Stop this branch after the four failed complete segments, preserve its checkpoints and policy timeline, and branch to a new frozen method: fit-only nested-OOF E235/V20Y tokens with an anchored positive dual decoder (parent log center plus bounded delta or equivalent positive convex anchor). A new freeze, source/data hashes, and gate are required before any run. No ZIP or official score exists.

Compliance gates remained closed: no official feedback, test labels, external weights/data, or query truth entered training or scoring.
