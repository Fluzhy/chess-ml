# chess-ml

A chess engine that learns from real Lichess games: a residual neural network with a
**policy head** (which move would a strong player pick?) and a **value head**
(win/draw/loss), combined with **Monte Carlo Tree Search** at play time — the
AlphaZero / Leela Chess Zero recipe, trained on human games. Runs in the browser as an
installable, offline-capable web app (desktop + iPhone).

**On Windows and not a "PC person"? Follow [windows/HOW-TO.md](windows/HOW-TO.md)**: four
double-click files, no typing commands.

See [PLAN.md](PLAN.md) for the architecture, encoding details and phase checklist.

## Setup

Python 3.10+:

```bash
pip install -r requirements.txt
python -m pytest tests          # Python tests
node --test tests/js/*.test.mjs # Python <-> browser encoding parity (Node 18+)
```

## 1. Data

```bash
# stream the first ~2 GB of a monthly Lichess file (~6.4 M games -> ~400 k qualifying games)
python -m data.download --month 2026-11 --max-mb 2000
# filter + encode into compressed shards in data/processed/{train,val}
python -m data.process data/raw/lichess_2026-11.first2000MB.pgn.zst --max-games 0
python -m data.stats            # print statistics again
```

Filters (all configurable, see `python -m data.process -h`): both players rated ≥ 2000;
no bullet/ultrabullet (estimated duration `base + 40 × increment` < 180 s); no
abandoned / unterminated / rules-infraction games; no games lost on time by a player who
was clearly winning (engine eval ≥ +2 when available, otherwise ≥ 3 points of material);
at least 10 plies. 2 % of games (by game id) go to the validation split.

## 2. Training

```bash
python -m training.device --bench      # what hardware PyTorch sees + speed estimate
python -m training.train --data data/processed --out runs/main --blocks 6 --filters 64 --steps 60000
# re-run the same command to resume after an interruption
python -m training.export_onnx runs/main/last.pt web/model/model.onnx
```

### Training on Windows with an AMD Radeon GPU (e.g. RX 9060 XT 16 GB)

PyTorch supports recent Radeon cards on Windows through AMD's **ROCm** builds. A ROCm build
exposes the GPU through the normal `torch.cuda` API, so this code needs no changes.

1. Install the latest **AMD Software: Adrenalin Edition** driver (the ROCm PyTorch release notes
   list the minimum driver version).
2. Install the Python version AMD's instructions ask for, from python.org, then create a venv:
   ```powershell
   py -3.12 -m venv .venv
   .venv\Scripts\activate
   ```
3. Install PyTorch for ROCm on Windows by following AMD's current page (it gives the exact
   `pip install` wheel URLs for your driver/ROCm version):
   https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/install/installrad/windows/install-pytorch.html
4. Install the rest **without** letting pip replace torch:
   ```powershell
   pip install chess zstandard numpy onnx onnxruntime pytest
   ```
5. Check: `python -m training.device --bench` should print `AMD ROCm/HIP ... GPU Radeon RX 9060 XT`.
   If it says CPU, the ROCm torch wheel isn't the one installed (`pip show torch`).
6. Download + process data as above, then train a bigger net, e.g.
   ```powershell
   python -m training.train --out runs/big --blocks 10 --filters 128 --batch 2048 --steps 100000
   ```

If ROCm doesn't work on your setup, alternatives are WSL2 + ROCm for Linux, or a cloud GPU
(Google Colab / Kaggle have free NVIDIA T4s).

## 3–4. Search and strength

```bash
python -m eval.match nn:runs/main/last.pt:200 random --games 20
python -m eval.match nn:runs/main/last.pt:200 sf:elo=1500 --games 40   # needs Stockfish installed
python -m eval.gauntlet runs/main --sims 100 --games 20                # random + checkpoints + Stockfish
```

## 6. Web app (play + analysis, works offline)

`web/` is a static site with no build step: plain ES modules, chess.js for the rules, and
onnxruntime-web (WASM) running the network + MCTS in a Web Worker.

```bash
python -m training.export_onnx runs/main/last.pt web/model/model.onnx   # put your model in
python -m http.server 8000 --directory web                            # open http://localhost:8000
```

Features: drag-and-drop and tap-to-move (mouse + touch), legal-move dots, last-move/check
highlights, promotion picker; **Play** (choose colour + strength = simulations per move) and
**Analyze** (eval bar with White's expected score, network W/D/L, top moves with search share +
policy probability, best line, best-move arrow; tap a row to play it); move list with
navigation (← → keys), undo, new game, flip, PGN/FEN import, copy, download. The game is saved
in the browser, so it survives reloads.

The GitHub Pages workflow stamps a new cache version into `web/sw.js` on every deploy, so
installed apps update automatically. (If you host elsewhere, bump `VERSION` in `web/sw.js` by hand.)

### Free hosting on GitHub Pages

1. Push this repo to GitHub as a **public** repo (free Pages needs public; private works with
   GitHub Pro, or use Cloudflare Pages / Netlify, which serve the `web/` folder for free too).
2. On GitHub: **Settings → Pages → Build and deployment → Source: GitHub Actions**.
3. Push to `main`. The workflow `.github/workflows/pages.yml` publishes `web/`.
   The URL is `https://<your-user>.github.io/chess-ml/` (shown under Settings → Pages and in the
   Actions run).

### Install on iPhone

Open the URL in **Safari** → Share button → **Add to Home Screen**. It opens full-screen like
an app. After the first visit everything (including the model) is cached, so it works offline.
To get an update, open it while online, then close and reopen it.

### Tests for the web app

```bash
node --test tests/js/*.test.mjs                        # encoding parity + JS MCTS
python -m http.server 8765 --directory web &           # then, with Playwright installed:
node tests/web/e2e.cjs http://localhost:8765/          # desktop mouse + iPhone touch emulation
```

## Layout

```
data/      download + PGN processing      engine/   encoding, network, MCTS
training/  training, device check, ONNX    eval/     matches, Elo estimates
web/       browser PWA                     tests/    pytest + node parity tests
```
