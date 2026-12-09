"""Play matches between players and estimate the Elo difference.

Player specs:
    random                         uniformly random legal moves
    nn:PATH[:SIMS]                 network (.pt or .onnx) + MCTS with SIMS simulations (0 = raw policy)
    sf:skill=N[,movetime=S]        Stockfish at Skill Level N (0..20)
    sf:elo=N[,movetime=S]          Stockfish with UCI_LimitStrength at UCI_Elo N (1320..3190)

Examples:
    python -m eval.match nn:runs/main/last.pt:100 random --games 20
    python -m eval.match nn:runs/main/last.pt:200 sf:elo=1320 --games 40

Every opening from a small book is played twice with colours swapped, so results are not
biased by colour or by deterministic repetition of the same game.
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import shutil
import sys
import time

import chess
import chess.pgn

from engine.evaluator import terminal_value

# Balanced, common openings (a few plies each) to diversify games.
OPENINGS = [
    "", "e4 e5", "e4 c5", "e4 e6", "e4 c6", "d4 d5", "d4 Nf6", "c4", "Nf3 d5", "e4 d5",
    "e4 e5 Nf3 Nc6", "e4 c5 Nf3 d6", "e4 c5 Nc3", "e4 e6 d4 d5", "e4 c6 d4 d5", "d4 d5 c4 e6",
    "d4 d5 c4 c6", "d4 Nf6 c4 g6", "d4 Nf6 c4 e6", "c4 e5", "e4 e5 Nf3 Nc6 Bb5", "e4 e5 Nf3 Nc6 Bc4",
    "e4 g6", "d4 f5", "e4 d6", "Nf3 Nf6 g3", "e4 e5 Nf3 Nf6", "d4 d5 Nf3 Nf6", "e4 Nf6", "b3",
    "e4 c5 Nf3 e6", "d4 Nf6 Nf3 e6", "e4 e5 f4", "d4 d5 Bf4", "c4 c5", "e4 e5 Nc3", "d4 e6 c4 b6",
    "e4 c5 c3", "g3 d5", "e4 e5 d4 exd4",
]
MAX_PLIES = 400  # adjudicate as draw after this many plies


# ----------------------------------------------------------------------------- players

class RandomPlayer:
    name = "random"

    def __init__(self, seed=None):
        self.rng = random.Random(seed)

    def play(self, board):
        return self.rng.choice(list(board.legal_moves))

    def close(self):
        pass


class NNPlayer:
    def __init__(self, path, sims=100, seed=None):
        from engine.evaluator import Evaluator
        from engine.mcts import MCTS, SearchConfig
        import numpy as np
        self.ev = Evaluator(path, threads=1)
        self.sims = sims
        self.mcts = MCTS(self.ev, SearchConfig(simulations=max(sims, 1)), rng=np.random.default_rng(seed))
        self.name = f"nn:{os.path.basename(path)}:{sims}"

    def play(self, board):
        if self.sims == 0:
            moves, priors, _ = self.ev.evaluate(board)
            return moves[int(priors.argmax())]
        return self.mcts.search(board).move

    def close(self):
        pass


def find_stockfish():
    return shutil.which("stockfish") or ("/usr/games/stockfish" if os.path.exists("/usr/games/stockfish") else None)


class StockfishPlayer:
    def __init__(self, skill=None, elo=None, movetime=0.05, depth=None):
        import chess.engine
        exe = find_stockfish()
        if not exe:
            raise RuntimeError("Stockfish not found: install it (apt install stockfish / stockfishchess.org)")
        self.engine = chess.engine.SimpleEngine.popen_uci(exe)
        opts = {"Threads": 1, "Hash": 16}
        if elo is not None:
            opts.update({"UCI_LimitStrength": True, "UCI_Elo": int(elo)})
            self.name = f"sf:elo={elo}"
        else:
            opts["Skill Level"] = int(skill or 0)
            self.name = f"sf:skill={skill or 0}"
        self.engine.configure(opts)
        self.limit = chess.engine.Limit(time=movetime, depth=depth)

    def play(self, board):
        return self.engine.play(board, self.limit).move

    def close(self):
        self.engine.quit()


def make_player(spec: str, seed=None):
    kind, _, rest = spec.partition(":")
    if kind == "random":
        return RandomPlayer(seed)
    if kind == "nn":
        path, sims = rest, 100
        if rest.rsplit(":", 1)[-1].isdigit():
            path, s = rest.rsplit(":", 1)
            sims = int(s)
        return NNPlayer(path, sims, seed)
    if kind == "sf":
        kw = dict(kv.split("=") for kv in rest.split(",") if kv)
        return StockfishPlayer(skill=kw.get("skill"), elo=kw.get("elo"),
                               movetime=float(kw.get("movetime", 0.05)),
                               depth=int(kw["depth"]) if "depth" in kw else None)
    raise ValueError(f"unknown player spec {spec!r}")


# ----------------------------------------------------------------------------- games

def play_game(white, black, opening: str = ""):
    board = chess.Board()
    for san in opening.split():
        board.push_san(san)
    players = {chess.WHITE: white, chess.BLACK: black}
    while True:
        t = terminal_value(board)
        if t is not None:
            if t == 0:
                result = "1/2-1/2"
            else:
                result = "0-1" if board.turn == chess.WHITE else "1-0"
            break
        if board.ply() >= MAX_PLIES:
            result = "1/2-1/2"
            break
        board.push(players[board.turn].play(board))
    return result, board


def _game_job(job):
    a_spec, b_spec, opening, a_white, seed = job
    a, b = make_player(a_spec, seed), make_player(b_spec, seed + 1)
    try:
        white, black = (a, b) if a_white else (b, a)
        result, board = play_game(white, black, opening)
    finally:
        a.close()
        b.close()
    score_a = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}[result]
    if not a_white:
        score_a = 1.0 - score_a
    game = chess.pgn.Game.from_board(board)
    game.headers.update(White=white.name, Black=black.name, Result=result, Event="eval match")
    return score_a, result, str(game)


# ----------------------------------------------------------------------------- Elo

def elo_from_score(score: float) -> float:
    score = min(max(score, 1e-3), 1 - 1e-3)
    return -400.0 * math.log10(1.0 / score - 1.0)


def summarize(scores: list[float]) -> dict:
    n = len(scores)
    w = sum(1 for s in scores if s == 1.0)
    d = sum(1 for s in scores if s == 0.5)
    l = n - w - d
    mean = sum(scores) / n
    var = sum((s - mean) ** 2 for s in scores) / max(n - 1, 1)
    if var > 0:
        se = math.sqrt(var / n)
        lo, hi = max(mean - 1.96 * se, 0.0), min(mean + 1.96 * se, 1.0)
    else:  # all results identical (e.g. 10/10): Wilson interval avoids a zero-width CI
        z = 1.96
        c = (mean + z * z / (2 * n)) / (1 + z * z / n)
        h = z * math.sqrt(mean * (1 - mean) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        lo, hi = max(c - h, 0.0), min(c + h, 1.0)
    return dict(games=n, wins=w, draws=d, losses=l, score=round(mean, 4),
                elo_diff=round(elo_from_score(mean)), elo_low=round(elo_from_score(lo)), elo_high=round(elo_from_score(hi)))


def run_match(a: str, b: str, games: int, workers: int, seed: int = 0, pgn_out: str | None = None, verbose=True) -> dict:
    jobs = []
    for g in range(games):
        opening = OPENINGS[(g // 2) % len(OPENINGS)]
        jobs.append((a, b, opening, g % 2 == 0, seed + 1000 * g))
    t0 = time.time()
    scores, pgns = [], []
    with mp.Pool(workers) as pool:
        for i, (s, res, pgn) in enumerate(pool.imap_unordered(_game_job, jobs), 1):
            scores.append(s)
            pgns.append(pgn)
            if verbose:
                sm = summarize(scores)
                print(f"\r  {i}/{games}  +{sm['wins']} ={sm['draws']} -{sm['losses']}  score {sm['score']:.3f}", end="", flush=True)
    if verbose:
        print()
    out = summarize(scores)
    out.update(a=a, b=b, seconds=round(time.time() - t0, 1))
    if pgn_out:
        os.makedirs(os.path.dirname(pgn_out) or ".", exist_ok=True)
        with open(pgn_out, "w") as f:
            f.write("\n\n".join(pgns) + "\n")
    return out


def format_result(r: dict) -> str:
    return (f"{r['a']}  vs  {r['b']}:  +{r['wins']} ={r['draws']} -{r['losses']}  ({r['games']} games)  "
            f"score {100 * r['score']:.1f}%  Elo diff {r['elo_diff']:+d}  [95% CI {r['elo_low']:+d} .. {r['elo_high']:+d}]")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--games", type=int, default=20)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pgn", default=None, help="write games to this PGN file")
    args = ap.parse_args(argv)
    r = run_match(args.a, args.b, args.games, args.workers, args.seed, args.pgn)
    print(format_result(r))
    print(json.dumps(r))


if __name__ == "__main__":
    sys.exit(main())
