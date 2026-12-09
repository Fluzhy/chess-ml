"""Generate golden vectors so the browser encoding can be checked against Python.

    python -m tests.make_golden          # writes tests/golden/encoding_golden.json

For a set of games (random games biased towards promotions/castling/en passant, plus
special positions) we record at every ply: the FEN, the compact encoding (mailbox, flags,
ep, halfmove), every legal move with its policy index, and the terminal value. For a subset
we also store the full input planes (as indices of non-zero entries + halfmove value).
The node test (tests/js/parity.test.mjs) replays the same moves with chess.js and our JS
encoder and requires an exact match.
"""
from __future__ import annotations

import json
import os
import random

import chess
import numpy as np

from engine import encoding as E
from engine.evaluator import terminal_value

OUT = os.path.join(os.path.dirname(__file__), "golden", "encoding_golden.json")

START_FENS = [
    chess.STARTING_FEN,
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",
    "4k3/1P6/8/8/8/8/6p1/4K3 w - - 0 1",
    "2r1k3/1P6/8/8/8/8/6p1/2R1K3 b - - 0 1",
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",
    "8/8/8/8/k2Pp2Q/8/8/4K3 b - d3 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
    "r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4",
    "8/8/4k3/8/8/2K5/8/6R1 w - - 95 80",
]


TERMINAL_FENS = [
    "8/8/4k3/8/8/2K5/8/8 w - - 0 1",            # K v K
    "8/8/4k3/8/8/2K5/8/6N1 w - - 0 1",          # KN v K
    "8/8/4k3/8/8/2K5/8/5NN1 w - - 0 1",         # KNN v K (not insufficient in python-chess)
    "8/8/4k3/4n3/8/2K5/8/6N1 w - - 0 1",        # KN v KN
    "8/8/4k3/8/8/2K5/8/6B1 w - - 0 1",          # KB v K
    "8/8/4k3/4b3/8/2K5/8/6B1 w - - 0 1",        # KB v KB, opposite colours
    "8/8/4k3/5b2/8/2K5/8/6B1 w - - 0 1",        # KB v KB, same colour
    "8/8/4k3/8/8/2K5/8/4B1B1 w - - 0 1",        # KBB same colour v K
    "8/8/4k3/8/8/2K5/8/5BB1 w - - 0 1",         # KBB opposite colours v K
    "8/8/4k3/4q3/8/2K5/8/6N1 w - - 0 1",        # KN v KQ
    "8/8/4k3/4p3/8/2K5/8/8 w - - 0 1",          # pawn
    "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",           # stalemate
    "R5k1/5ppp/8/8/8/8/8/6K1 b - - 100 80",     # mate beats 50-move rule
    "8/8/4k3/8/8/2K5/8/6R1 w - - 100 80",       # 50-move rule
    "8/8/4k3/8/8/2K5/8/6R1 w - - 99 80",
]


def record_game(start_fen: str, rng: random.Random, max_plies: int, full_planes: bool, script=None):
    board = chess.Board(start_fen)
    moves_uci, positions = [], []
    for _ in range(max_plies + 1):
        mb, fl, ep, hm = E.board_to_compact(board)
        legal = list(board.legal_moves)
        pos = dict(fen=board.fen(), mailbox="".join("0123456789abc"[x] for x in mb), flags=int(fl),
                   ep=int(ep), halfmove=int(hm),
                   moves={m.uci(): E.encode_move(m, board.turn) for m in legal},
                   terminal=terminal_value(board, legal))
        if full_planes:
            p = E.board_to_planes(board).reshape(-1)
            pos["planes_nonzero"] = [int(i) for i in np.nonzero(p)[0]]
            pos["halfmove_value"] = float(p[E.P_HALFMOVE * 64])
        positions.append(pos)
        if pos["terminal"] is not None or not legal:
            break
        if script is not None:
            if len(moves_uci) >= len(script):
                break
            m = chess.Move.from_uci(script[len(moves_uci)])
            moves_uci.append(m.uci())
            board.push(m)
            continue
        pawn = [m for m in legal if board.piece_type_at(m.from_square) == chess.PAWN]
        # sometimes shuffle knights back and forth to create repetitions
        if rng.random() < 0.3:
            knight = [m for m in legal if board.piece_type_at(m.from_square) == chess.KNIGHT]
            pool = knight or legal
        else:
            pool = pawn if pawn and rng.random() < 0.35 else legal
        m = rng.choice(pool)
        moves_uci.append(m.uci())
        board.push(m)
    return dict(start=start_fen, moves=moves_uci, positions=positions)


def main():
    rng = random.Random(1234)
    games = []
    for i, fen in enumerate(START_FENS):
        games.append(record_game(fen, rng, 60, full_planes=True))
    shuffle = "g1f3 g8f6 f3g1 f6g8".split()
    scripted = [
        (chess.STARTING_FEN, shuffle * 2),                                   # threefold repetition
        (chess.STARTING_FEN, "e2e4 e7e5".split() + shuffle * 2),
        ("r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",               # castling-right changes
         "e1f1 e8f8 f1e1 f8e8 e1f1 e8f8 f1e1 f8e8".split()),
        ("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",    # ep then repetition
         "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8".split()),
    ]
    for fen, script in scripted:
        games.append(record_game(fen, rng, 60, full_planes=True, script=script))
    for i in range(40):
        games.append(record_game(chess.STARTING_FEN, rng, 150, full_planes=i < 4))
    terminal_cases = []
    for fen in TERMINAL_FENS:
        b = chess.Board(fen)
        terminal_cases.append(dict(fen=fen, terminal=terminal_value(b), insufficient=b.is_insufficient_material()))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(dict(policy_size=E.POLICY_SIZE, num_planes=E.NUM_PLANES, games=games,
                       terminal_cases=terminal_cases), f, separators=(",", ":"))
    n = sum(len(g["positions"]) for g in games)
    reps = sum(1 for g in games for p in g["positions"] if p["flags"] & E.F_REPETITION)
    eps = sum(1 for g in games for p in g["positions"] if p["ep"] != E.EP_NONE)
    promos = sum(1 for g in games for p in g["positions"] for u in p["moves"] if len(u) == 5)
    print(f"wrote {OUT}: {len(games)} games, {n} positions ({reps} with repetition flag, {eps} with ep, "
          f"{promos} promotion moves), {os.path.getsize(OUT) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
