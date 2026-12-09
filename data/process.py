"""Turn a Lichess .pgn.zst file into compressed numpy training shards.

    python -m data.process data/raw/lichess_2026-11.first2000MB.pgn.zst --max-games 200000

Pipeline
  1. The main process streams + decompresses the PGN, parses headers and applies the
     cheap header filters (ratings, time control, termination, result).
  2. Worker processes replay the moves with python-chess, apply the move-level filters
     (length, "lost on time while winning") and encode every position.
  3. Positions are written to shuffled shards in data/processed/{train,val}/ ; the
     validation split is chosen per game (hash of the game id), so no game is split.

Each shard (.npz) holds, per position:
    mailbox  uint8[N,64]   pieces from side-to-move's view (see engine/encoding.py)
    flags    uint8[N]      castling + repetition bits
    ep       uint8[N]      en-passant square (mirrored frame) or 255
    halfmove uint8[N]      50-move-rule counter
    move     uint16[N]     policy index of the move actually played
    result   int8[N]       final game result from side-to-move's view (+1 win, 0 draw, -1 loss)
    ply      uint16[N]     ply number within the game
    game     uint32[N]     game number (index into this processing run)
"""
from __future__ import annotations

import argparse
import collections
import io
import json
import multiprocessing as mp
import os
import re
import sys
import time
import zlib

import chess
import numpy as np
import zstandard

from engine.encoding import board_to_compact, encode_move

# ----------------------------------------------------------------------------- filters

DEFAULTS = dict(
    min_elo=2000,
    min_seconds=180,          # estimated game duration base + 40*inc; below = bullet/ultrabullet
    min_plies=10,
    forfeit_eval=2.0,         # skip time forfeits where the flagged side's eval >= this (pawns)
    forfeit_material=3,       # ... or (no eval available) material advantage >= this
    val_every=50,             # ~2% of games go to validation
)
BAD_TERMINATIONS = {"Abandoned", "Rules infraction", "Unterminated"}
RESULTS = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}
PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}

_HEADER_RE = re.compile(r'^\[(\w+) "(.*)"\]\s*$')
_COMMENT_RE = re.compile(r"\{[^}]*\}")
_EVAL_RE = re.compile(r"\[%eval ([^\]\s]+)\]")
_MOVENUM_RE = re.compile(r"^\d+\.+$")
_RESULT_TOKENS = {"1-0", "0-1", "1/2-1/2", "*"}


def time_control_seconds(tc: str) -> float | None:
    """'180+2' -> 180 + 40*2 = 260. Correspondence ('-') -> inf. Unparseable -> None."""
    if tc == "-":
        return float("inf")
    try:
        base, inc = tc.split("+")
        return int(base) + 40 * int(inc)
    except ValueError:
        return None


def speed_category(seconds: float) -> str:
    if seconds == float("inf"):
        return "correspondence"
    if seconds < 30:
        return "ultrabullet"
    if seconds < 180:
        return "bullet"
    if seconds < 480:
        return "blitz"
    if seconds < 1500:
        return "rapid"
    return "classical"


def header_filter(h: dict, cfg: dict) -> str | None:
    """Return a rejection reason, or None if the game passes the header-level filters."""
    if h.get("Variant", "Standard") != "Standard" or "FEN" in h:
        return "variant/fen"
    if h.get("Result") not in RESULTS:
        return "no result"
    try:
        if int(h.get("WhiteElo", 0)) < cfg["min_elo"] or int(h.get("BlackElo", 0)) < cfg["min_elo"]:
            return "rating < min"
    except ValueError:
        return "rating < min"
    secs = time_control_seconds(h.get("TimeControl", ""))
    if secs is None:
        return "bad time control"
    if secs < cfg["min_seconds"]:
        return "bullet"
    if h.get("Termination", "Normal") in BAD_TERMINATIONS:
        return "abandoned/unterminated/rules"
    return None


def parse_eval(s: str) -> float:
    if s.startswith("#"):
        return 100.0 if not s.startswith("#-") else -100.0
    return float(s)


def material_balance(board: chess.Board, color: bool) -> int:
    total = 0
    for pt, v in PIECE_VALUES.items():
        total += v * (len(board.pieces(pt, color)) - len(board.pieces(pt, not color)))
    return total


# ----------------------------------------------------------------------------- worker

def encode_game(job):
    """Replay one game and encode all positions. Returns (status, payload)."""
    movetext, result_white, termination, cfg = job
    evals = _EVAL_RE.findall(movetext)
    tokens = _COMMENT_RE.sub(" ", movetext).split()
    sans = []
    for t in tokens:
        if _MOVENUM_RE.match(t) or t in _RESULT_TOKENS or t.startswith("$"):
            continue
        if "." in t:  # e.g. "12.e4"
            t = t.split(".")[-1]
        t = t.rstrip("!?")
        if t:
            sans.append(t)
    if len(sans) < cfg["min_plies"]:
        return "too short", None

    board = chess.Board()
    n = len(sans)
    mailbox = np.empty((n, 64), np.uint8)
    flags = np.empty(n, np.uint8)
    ep = np.empty(n, np.uint8)
    halfmove = np.empty(n, np.uint8)
    move_idx = np.empty(n, np.uint16)
    result = np.empty(n, np.int8)
    seen = collections.Counter()
    seen[board._transposition_key()] += 1
    try:
        for i, san in enumerate(sans):
            key = board._transposition_key()
            mb, fl, e, hm = board_to_compact(board, repetition=seen[key] > 1)
            mv = board.parse_san(san)
            mailbox[i], flags[i], ep[i], halfmove[i] = mb, fl, e, hm
            move_idx[i] = encode_move(mv, board.turn)
            result[i] = result_white if board.turn == chess.WHITE else -result_white
            board.push(mv)
            seen[board._transposition_key()] += 1
    except (ValueError, AssertionError):
        return "illegal/unparseable move", None

    if termination == "Time forfeit" and result_white != 0:
        flagged = chess.BLACK if result_white == 1 else chess.WHITE
        if evals:
            ev = parse_eval(evals[-1])  # white's point of view
            adv = ev if flagged == chess.WHITE else -ev
            if adv >= cfg["forfeit_eval"]:
                return "lost on time while winning", None
        elif material_balance(board, flagged) >= cfg["forfeit_material"]:
            return "lost on time while winning", None

    return "ok", dict(mailbox=mailbox, flags=flags, ep=ep, halfmove=halfmove, move=move_idx,
                      result=result, ply=np.arange(n, dtype=np.uint16))


def encode_batch(batch):
    return [(meta, *encode_game(job)) for meta, job in batch]


# ----------------------------------------------------------------------------- reading

def iter_games(path: str):
    """Yield (headers dict, movetext str) from a .pgn or .pgn.zst file (tolerates truncation)."""
    raw = open(path, "rb")
    if path.endswith(".zst"):
        stream = zstandard.ZstdDecompressor().stream_reader(raw, read_size=1 << 20)
    else:
        stream = raw
    text = io.TextIOWrapper(stream, encoding="utf-8", errors="replace")
    headers, moves = {}, []
    try:
        for line in text:
            if line.startswith("["):
                if moves:
                    yield headers, " ".join(moves)
                    headers, moves = {}, []
                m = _HEADER_RE.match(line)
                if m:
                    headers[m.group(1)] = m.group(2)
            elif line.strip():
                moves.append(line.strip())
            elif moves:
                yield headers, " ".join(moves)
                headers, moves = {}, []
    except zstandard.ZstdError:
        pass  # truncated download: the last (partial) game is dropped
    # a trailing game without a final blank line may be truncated: drop it


# ----------------------------------------------------------------------------- writer

class ShardWriter:
    FIELDS = ("mailbox", "flags", "ep", "halfmove", "move", "result", "ply", "game")

    def __init__(self, out_dir: str, shard_size: int, seed: int = 0):
        self.out_dir, self.shard_size = out_dir, shard_size
        os.makedirs(out_dir, exist_ok=True)
        self.buf = collections.defaultdict(list)
        self.count = 0
        self.shards = 0
        self.rng = np.random.default_rng(seed)

    def add(self, arrays: dict):
        for k in self.FIELDS:
            self.buf[k].append(arrays[k])
        self.count += len(arrays["move"])
        if self.count >= self.shard_size:
            self.flush()

    def flush(self):
        if not self.count:
            return
        data = {k: np.concatenate(self.buf[k]) for k in self.FIELDS}
        perm = self.rng.permutation(self.count)  # shuffle positions within the shard
        data = {k: v[perm] for k, v in data.items()}
        np.savez_compressed(os.path.join(self.out_dir, f"shard_{self.shards:05d}.npz"), **data)
        self.shards += 1
        self.buf.clear()
        self.count = 0


# ----------------------------------------------------------------------------- main

def process(path: str, out: str, max_games: int, workers: int, shard_size: int, cfg: dict):
    for split in ("train", "val"):
        d = os.path.join(out, split)
        if os.path.isdir(d):
            for f in os.listdir(d):
                if f.endswith(".npz"):
                    os.remove(os.path.join(d, f))
    writers = {"train": ShardWriter(os.path.join(out, "train"), shard_size, 1),
               "val": ShardWriter(os.path.join(out, "val"), shard_size, 2)}

    st = dict(games_scanned=0, rejected=collections.Counter(), games_kept=0,
              games_by_split=collections.Counter(), positions_by_split=collections.Counter(),
              result_games=collections.Counter(), result_positions_stm=collections.Counter(),
              speed=collections.Counter(), termination=collections.Counter(),
              plies=[], elo=[])
    t0 = time.time()

    import threading
    inflight = threading.BoundedSemaphore(workers * 8)  # back-pressure for pool.imap

    def candidates():
        batch = []
        for headers, movetext in iter_games(path):
            st["games_scanned"] += 1
            reason = header_filter(headers, cfg)
            if reason:
                st["rejected"][reason] += 1
                continue
            meta = dict(id=headers.get("Site", "").rsplit("/", 1)[-1], result=headers["Result"],
                        speed=speed_category(time_control_seconds(headers["TimeControl"])),
                        termination=headers.get("Termination", "Normal"),
                        elo=(int(headers["WhiteElo"]) + int(headers["BlackElo"])) / 2)
            batch.append((meta, (movetext, RESULTS[headers["Result"]], meta["termination"], cfg)))
            if len(batch) == 64:
                inflight.acquire()
                yield batch
                batch = []
        if batch:
            inflight.acquire()
            yield batch

    game_no = 0
    with mp.Pool(workers) as pool:
        for results in pool.imap(encode_batch, candidates()):
            inflight.release()
            for meta, status, arrays in results:
                if status != "ok":
                    st["rejected"][status] += 1
                    continue
                if max_games and game_no >= max_games:
                    break
                split = "val" if zlib.crc32(meta["id"].encode()) % cfg["val_every"] == 0 else "train"
                arrays["game"] = np.full(len(arrays["move"]), game_no, np.uint32)
                writers[split].add(arrays)
                game_no += 1
                n = len(arrays["move"])
                st["games_by_split"][split] += 1
                st["positions_by_split"][split] += n
                st["result_games"][meta["result"]] += 1
                for r, c in zip(*np.unique(arrays["result"], return_counts=True)):
                    st["result_positions_stm"][int(r)] += int(c)
                st["speed"][meta["speed"]] += 1
                st["termination"][meta["termination"]] += 1
                st["plies"].append(n)
                st["elo"].append(meta["elo"])
                if game_no % 5000 == 0:
                    el = time.time() - t0
                    print(f"  {game_no:>8} games kept / {st['games_scanned']:>9} scanned, "
                          f"{sum(st['positions_by_split'].values()):>10} positions, "
                          f"{game_no / el:6.0f} games/s", flush=True)
            if max_games and game_no >= max_games:
                pool.terminate()
                break
    for w in writers.values():
        w.flush()

    plies = np.array(st["plies"])
    elo = np.array(st["elo"])
    stats = dict(
        source=os.path.basename(path), filters=cfg, seconds=round(time.time() - t0, 1),
        games_scanned=st["games_scanned"], games_kept=game_no,
        rejected=dict(st["rejected"].most_common()),
        games_by_split=dict(st["games_by_split"]), positions_by_split=dict(st["positions_by_split"]),
        positions_total=int(sum(st["positions_by_split"].values())),
        result_games=dict(st["result_games"]),
        result_positions_side_to_move={{1: "win", 0: "draw", -1: "loss"}[k]: v
                                       for k, v in sorted(st["result_positions_stm"].items())},
        speed=dict(st["speed"].most_common()), termination=dict(st["termination"].most_common()),
        plies=dict(mean=float(plies.mean()), median=float(np.median(plies)), max=int(plies.max())) if len(plies) else {},
        avg_elo=dict(mean=float(elo.mean()), median=float(np.median(elo))) if len(elo) else {},
    )
    with open(os.path.join(out, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("pgn", help=".pgn or .pgn.zst file")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "processed"))
    ap.add_argument("--max-games", type=int, default=200_000, help="qualifying games to keep (0 = all)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--shard-size", type=int, default=1_000_000, help="positions per shard")
    for k, v in DEFAULTS.items():
        ap.add_argument("--" + k.replace("_", "-"), type=type(v), default=v)
    args = ap.parse_args(argv)
    cfg = {k: getattr(args, k) for k in DEFAULTS}
    stats = process(args.pgn, args.out, args.max_games, args.workers, args.shard_size, cfg)
    from data.stats import print_stats
    print_stats(stats)


if __name__ == "__main__":
    sys.exit(main())
