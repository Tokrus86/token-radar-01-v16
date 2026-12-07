# Token Radar v16

[![make.fun](https://make.fun/badge/token-radar-01.svg)](https://make.fun/competitions/token-radar-01)
[![rank](https://make.fun/badge/token-radar-01/Tokrus86/token-radar-01-v16/rank.svg)](https://make.fun/competitions/token-radar-01)
[![reward](https://make.fun/badge/token-radar-01/Tokrus86/token-radar-01-v16/reward.svg)](https://make.fun/competitions/token-radar-01)

A token-launch radar: 198 pre-token protocols, ranked by implied value —
P(token) × E[mcap] — with a farm plan that charges T-bill carry.

## How to run

```sh
MAKEFUN_OUTPUT_DIR=out node main.ts --input snapshot.json
```

Reads a DefiLlama snapshot (the kit's `input/snapshot.json`, sealed 2026-11-14),
scores the board, and writes `board.json`, `dashboard/`,
`screenshots/` and `dossier.json` into the output directory
(`MAKEFUN_OUTPUT_DIR`, default `/output`). Node 22+, standard library only.
Run it twice: the dossier is byte-identical.

## What it is

- **Value model** — size curve only: ln(mcap/TVL) ~ ln TVL, OLS on 94 priced
  comps. Every other term (category, chain count, 7-day growth, no-token age,
  vintage year) was tested and NOT kept: none lowers the miss in leave-one-out
  AND in the expanding walk-forward. A random-hash placebo flatters LOO but
  wrecks the walk-forward, so it is rejected and shown as rejected.
- **Odds model** — logit ridge on 518 peers, outcome "records a token"
  (symbol ≠ null). Kept: age buckets, age squared, ln TVL, 7-day growth,
  category, versioned name. Base rate 0.597, flat Brier 0.241. Age squared
  is the newest kept term: it lowers Brier in both leave-one-out
  (0.176 → 0.173) and walk-forward (0.203 → 0.199).
- **Farm economics** — expected drop = P × 5% × (E[mcap]/TVL) × deposit,
  minus fees minus T-bill carry (4.2% a year on the deposit). Every verdict is
  read at the SAME $5,000 deposit. FARM needs net ≥ $50 and ≥ $5/hour;
  WATCH is within $25 of breakeven; PASS loses more than $25.
- **Board** — 198 rows: 40 watchlist + 138 clean pre-token under the $50M
  floor + 20 off-list. Total implied $885.8M. FARM 13 / WATCH 167 / PASS 18.

## Validation (program output)

| model | LOO | walk-forward | random holdout | flat WF |
|---|---|---|---|---|
| value (miss) | ×3.65 | **×2.08** | — | ×4.16 |
| odds (Brier / AUC) | 0.1733 / 0.807 | 0.1990 / 0.770 | 0.1887 / 0.784 | 0.241 |

Range honesty: the stated P25–P75 interval holds 54.3% of actual mcaps
(ideal 50%); P10–P90 holds 84.0% (ideal 80%). Board checksum
`99dd33afa9e2…` is printed by the program from the board itself.

## The honest miss

The odds walk-forward is the one number this radar does NOT win outright.
On a chronological holdout (train before 2025, test 2025 and later) this
radar scores Brier 0.2471 / AUC 0.677, and no fixed chronological split
reaches AUC above ~0.69 with snapshot features — while the leader claims
Brier 0.168 / AUC 0.798. Their flat Brier (0.229) matches a random-split
flat (~0.24), not a chronological one, so their claim sits at the
random-split level. On a random 25% holdout this radar scores Brier
0.1887 / AUC 0.784. The cover prints all four splits side by side,
because a radar that hides its miss is not a radar.
