# Strength report: `ckpt_0007000.pt`

- step: 7000, simulations/move: 100, games/match: 20, date: 2026-12-10 00:02

| Opponent | W | D | L | Score | Elo diff (95% CI) | Est. Elo |
|---|---|---|---|---|---|---|
| random mover | 20 | 0 | 0 | 100% | +1200 (+287..+1200) |  |
| checkpoint step 1000 | 20 | 0 | 0 | 100% | +1200 (+287..+1200) |  |
| checkpoint step 3000 | 17 | 2 | 1 | 90% | +382 (+225..+1200) |  |
| checkpoint step 6000 | 5 | 7 | 8 | 42% | -53 (-194..+73) |  |
| Stockfish skill=0 | 15 | 2 | 3 | 80% | +241 (+96..+577) | ~1561 (1416..1897) |
| Stockfish elo=1500 | 6 | 4 | 10 | 40% | -70 (-237..+68) | ~1430 (1263..1568) |
| Stockfish elo=1800 | 1 | 3 | 16 | 12% | -338 (-940..-195) | ~1462 (860..1605) |

**Rough Elo estimate (Stockfish-anchored): 1478**

Scores of 0% or 100% only bound the Elo difference (shown clipped at +-1200).
