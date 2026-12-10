# ML Chess Engine — Plan

A chess engine that learns from real Lichess games, AlphaZero/Leela style:
a residual CNN with a **policy head** (which move would a strong player choose?)
and a **value head** (win / draw / loss from this position), combined with
**MCTS (PUCT)** at play time. The trained model is exported to **ONNX** and runs
in the browser (onnxruntime-web, inside a Web Worker) in an installable **PWA**
that works on desktop and iPhone Safari.

## Repository layout

```
PLAN.md               this file (architecture + phase checklist)
README.md             how to run everything
requirements.txt      Python dependencies
engine/               shared core: board/move encoding, network, MCTS, game rules glue
  encoding.py         board -> input planes, move <-> policy index (THE contract with the browser)
  model.py            residual network (policy + WDL value heads)
  mcts.py             PUCT Monte Carlo Tree Search
data/                 download + PGN processing (code); data/raw, data/processed are git-ignored
  download.py         streams a monthly Lichess .pgn.zst file
  process.py          filters games, encodes positions, writes compressed shards
  stats.py            dataset statistics
training/             training loop, checkpoints, ONNX export
eval/                 matches vs random / checkpoints / Stockfish, Elo estimates
web/                  static PWA (HTML/JS, no build step), deployable to GitHub Pages
tests/                pytest + node tests (incl. Python <-> JS encoding parity)
```

## Core design decisions

### Board encoding (input: 20 planes × 8 × 8, float32)
Always from the **side to move's point of view**: if Black is to move the
board is mirrored vertically (square `s -> s ^ 56`) and colours are swapped,
so the network always sees "us" moving "up" the board. Chess is symmetric
under this transform, so no colour plane is needed.
Square index = `rank*8 + file` (a1 = 0, h8 = 63), plane index `[row=rank][col=file]`.

| Plane | Meaning |
|------:|---------|
| 0–5   | our P, N, B, R, Q, K |
| 6–11  | their P, N, B, R, Q, K |
| 12    | repetition: this position already occurred earlier in the game (all 1s) |
| 13–16 | castling rights: our O-O, our O-O-O, their O-O, their O-O-O (all 1s) |
| 17    | en-passant target square (only if an en-passant capture is actually legal) |
| 18    | halfmove clock / 100, clipped to 1 (50-move-rule progress) |
| 19    | constant 1s (lets convolutions see the board edge) |

On disk a position is stored compactly (64-byte mailbox + flags) and expanded
to planes at training time.

### Move encoding (policy: 73 × 64 = 4672 logits, AlphaZero-style)
In the same mirrored frame. `index = move_type * 64 + from_square`.
* types 0–55: queen-like moves, `direction*7 + (distance-1)`, directions
  N, NE, E, SE, S, SW, W, NW (also used for queen promotions)
* types 56–63: knight moves
* types 64–72: under-promotions, `64 + piece*3 + dir` with piece ∈ {N,B,R},
  dir ∈ {capture-left, straight, capture-right}

Illegal moves are masked out at inference time.

### Network
Residual CNN: input conv → N residual blocks (two 3×3 convs + BN + ReLU,
optional squeeze-excitation) → heads.
* Policy head: 3×3 conv → 1×1 conv to 73 planes → 4672 logits.
* Value head: 1×1 conv → FC → 3 logits (Win/Draw/Loss for side to move).
  Win% for the UI = P(W) + ½·P(D); MCTS scalar value = P(W) − P(L).
* Default size chosen in Phase 2 (6–10 blocks, 64–128 filters).

Loss = cross-entropy(policy, move played) + cross-entropy(WDL, game result).

### Rules
python-chess in Python, chess.js in the browser. Game-ending conditions used
everywhere: checkmate, stalemate, insufficient material, threefold repetition
and the 50-move rule (both applied automatically, as Lichess does).

### Search
PUCT MCTS: `U = c_puct · P(a) · √N(parent) / (1 + N(a))`, Q from the network's
value, first-play urgency for unvisited children, optional Dirichlet noise
(self-play only), batched leaf evaluation with virtual loss (browser).

## Phase checklist

### Phase 1 — Data
- [x] Shared encoding module (`engine/encoding.py`) + unit tests (move encode/decode round-trip, mirroring, planes)
- [x] Streaming downloader for one monthly Lichess file (the full month is ~30 GB compressed / ~100 M games, so we stream it and stop after a configurable number of *qualifying* games; `--max-games 0` processes the whole month)
- [x] Filters: both players ≥ 2000, no bullet/ultrabullet (estimated duration `base + 40·inc < 180 s`), skip `Abandoned` / `Rules infraction` / `Unterminated`, skip time forfeits where the flagged player was winning (engine eval ≥ +2 if the game has evals, otherwise ≥ 3 points of material ahead), skip games shorter than 10 plies
- [x] Parallel processing into compressed numpy shards; validation split by game (no position leakage)
- [x] Statistics: games, positions, result distribution, filter reasons

### Phase 2 — Model and training
- [x] Residual network with policy + WDL value heads
- [x] Training script: AdamW, LR schedule (warm-up + cosine), checkpoints, resume, logging (loss, top-1 move accuracy, value accuracy), validation
- [x] GPU detection + guidance/time estimates if no NVIDIA GPU
- [x] ONNX export + check that ONNX output == PyTorch output
- [x] Small CPU run (6x64, 7,000 steps x 1,024 = 7.2 M positions, ~1.6 h): val move accuracy
      top-1 44.7 %, top-5 83.4 %. This model is in the web app for now.
- [ ] Main training run on the user's AMD RX 9060 XT (ROCm on Windows): see windows/HOW-TO.md

### Phase 3 — Search
- [x] PUCT MCTS in Python with configurable simulations
- [x] Correct terminal handling (mate, stalemate, repetition, 50-move, insufficient material) with tests

### Phase 4 — Measuring strength
- [x] Match runner: vs random mover, vs earlier checkpoints, vs Stockfish (low skill levels)
- [x] W/D/L + Elo estimate with error bars

### Phase 5 — Self-play (optional, later)
- [x] Compute estimate (below). **Not started: waiting for the go-ahead.**

  Cost is dominated by network evaluations: games x plies x simulations/move.
  With 200 simulations/move and ~120 plies per self-play game, that is ~24,000 evaluations per game.
  | Self-play volume | Evaluations | This cloud CPU (4 cores, ~5k evals/s) | Your RX 9060 XT + desktop CPU (~30-60k evals/s*) |
  |---|---|---|---|
  | 20k games (a smoke test of the loop) | 0.5 B | ~1 day | ~3-5 h |
  | 200k games (first real gains possible) | 5 B | ~12 days | ~1-2 days |
  | 1M+ games (AlphaZero-like progress for a small net) | 24 B+ | months | ~1-2 weeks |
  *Throughput is bounded by the Python tree search feeding the GPU (one process per CPU core,
  batched leaves), not by the GPU itself; small 6x64 nets evaluate very fast.
  Retraining between generations is cheap (minutes to an hour per generation on the GPU), and each
  gating match (e.g. 200 games at 200 sims) is ~1-2 % extra.
  Expectation: starting from the supervised net, early self-play generations often get *weaker*
  before they get stronger (the gating match keeps them from replacing the current model). Cheaper
  ways to gain strength come first: (1) a bigger net (10x128) trained on more Lichess data on the GPU
  (the full month is ~15x more games), (2) more search simulations at play time.
- [ ] Self-play loop, retraining, gating match (new model must beat old)

### Phase 6 — Web UI (PWA)
- [x] JS encoding identical to Python (verified by shared golden-vector test)
- [x] MCTS in a Web Worker using onnxruntime-web
- [x] Board: drag & drop + tap-to-move, legal-move/last-move/check highlights, promotion picker
- [x] Play vs engine (colour, strength = simulations), analysis mode (win %, top moves with probabilities, best line)
- [x] Move list, undo, new game, flip, PGN/FEN import + export
- [x] PWA manifest + service worker (offline), iPhone home-screen install
- [x] Free hosting instructions (GitHub Pages)

## Status log
- **Phase 1 done** (2026-12-09). Source: first 2 GB of `lichess_db_standard_rated_2026-11.pgn.zst`
  (the whole month is 30.9 GB). 6,408,051 games scanned -> **389,008 games kept (6.1 %)** ->
  **30,221,062 positions** (29.6 M train / 0.61 M val, 632 MB on disk). Results: 1-0 48.5 %,
  draw 7.6 %, 0-1 44.0 %. Avg rating 2185. Blitz 86 %, rapid 13 %. Rejected: rating 84.3 %,
  bullet 9.5 %, lost-on-time-while-winning 0.2 %. Processing ~950 games/s on 3 cores (7 min).
  Tests: 471 pytest cases (encoding round-trip/mirroring/planes, filters, end-to-end).
- Phase 2 code done: training (resume, cosine LR, checkpoints, val metrics), device check
  (NVIDIA CUDA / AMD ROCm / Apple MPS / CPU + options), ONNX export verified (max diff 1e-5).
  CPU benchmark (4 threads): 6x64 ~1,600 pos/s; 8x96 ~570; 10x128 ~310.
- Phase 3 done: Python MCTS (batched, virtual loss) + exact terminal rules; tests find mates,
  avoid stalemate, defend mate threats; 1,500 sims/s on 1 CPU thread with the 6x64 net (ONNX).
- Python <-> JS parity: 6,370 golden positions match exactly (compact encoding, full planes,
  every legal move's policy index, repetition, en passant, terminal rules).
- Phase 6 built and tested: 19/19 end-to-end checks in headless Chromium (desktop mouse + iPhone 13
  touch emulation: click/tap/drag moves, engine replies, undo, navigation, flip, PGN/FEN
  round-trip, promotion picker, mate/threefold detection, reload persistence, offline via service
  worker). JS MCTS ~340-370 sims/s in Chromium on 1 WASM thread with the 6x64 net (while training
  ran on the other cores). GitHub Pages deploy workflow in .github/workflows/pages.yml.
- **Phase 4 results** for the CPU model (step 7000, 100 sims/move, 20 games per match;
  full table in eval/reports/cpu6x64_step7000.md):
  vs random 20-0 | vs step-1000 checkpoint 20-0 | vs step 3000 +17 =2 -1 | vs step 6000 +5 =7 -8
  (equal within noise) | vs Stockfish skill 0 +15 =2 -3 | vs Stockfish UCI_Elo 1500 +6 =4 -10 |
  vs UCI_Elo 1800 +1 =3 -16. **Rough Elo ~1480** (Stockfish at 50 ms/move; +-100-150).
  Conclusion: training clearly helps; gains flatten at the end of the low-LR tail, so more
  data / a bigger net (GPU run) is the next lever.
