"""Board and move encoding shared by data processing, training, search and (mirrored
in JavaScript) the browser.

Everything is expressed from the point of view of the side to move: when Black is
to move, the board is mirrored vertically (square s -> s ^ 56) and colours are
swapped. See PLAN.md for the plane / policy layout.

Two representations of a position exist:
  * "compact"  – what is stored on disk (64-byte mailbox + a few scalars);
  * "planes"   – the float32 (20, 8, 8) network input, derived from the compact form.
Live positions (python-chess boards) are always encoded via the compact form so that
training data and play-time inputs go through the exact same code path.
"""
from __future__ import annotations

import numpy as np
import chess

NUM_PLANES = 20
NUM_MOVE_TYPES = 73
POLICY_SIZE = NUM_MOVE_TYPES * 64  # 4672

# Plane indices
P_OUR = 0          # 0..5  our P N B R Q K
P_THEIR = 6        # 6..11 their P N B R Q K
P_REPETITION = 12
P_CASTLING = 13    # 13..16 our K-side, our Q-side, their K-side, their Q-side
P_EP = 17
P_HALFMOVE = 18
P_ONES = 19

# Flag bits in the compact "flags" byte
F_OUR_OO, F_OUR_OOO, F_THEIR_OO, F_THEIR_OOO, F_REPETITION = 1, 2, 4, 8, 16
EP_NONE = 255

# Queen-like directions as (d_rank, d_file): N, NE, E, SE, S, SW, W, NW
QUEEN_DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
KNIGHT_DIRS = [(2, 1), (1, 2), (-1, 2), (-2, 1), (-2, -1), (-1, -2), (1, -2), (2, -1)]
UNDERPROMO_PIECES = [chess.KNIGHT, chess.BISHOP, chess.ROOK]

_QUEEN_LOOKUP = {}
for _d, (_dr, _df) in enumerate(QUEEN_DIRS):
    for _dist in range(1, 8):
        _QUEEN_LOOKUP[(_dr * _dist, _df * _dist)] = _d * 7 + (_dist - 1)
_KNIGHT_LOOKUP = {d: 56 + i for i, d in enumerate(KNIGHT_DIRS)}


def mirror_square(sq: int) -> int:
    return sq ^ 56


# --------------------------------------------------------------------------- moves

def encode_move(move: chess.Move, turn: bool) -> int:
    """Map a move (in real board coordinates) to a policy index for the side `turn`."""
    frm, to = move.from_square, move.to_square
    if turn == chess.BLACK:
        frm, to = mirror_square(frm), mirror_square(to)
    dr = (to >> 3) - (frm >> 3)
    df = (to & 7) - (frm & 7)
    if move.promotion and move.promotion != chess.QUEEN:
        if dr != 1 or abs(df) > 1:
            raise ValueError(f"bad under-promotion {move}")
        mtype = 64 + UNDERPROMO_PIECES.index(move.promotion) * 3 + (df + 1)
    elif (dr, df) in _KNIGHT_LOOKUP:
        mtype = _KNIGHT_LOOKUP[(dr, df)]
    else:
        mtype = _QUEEN_LOOKUP.get((dr, df))
        if mtype is None:
            raise ValueError(f"unencodable move {move}")
    return mtype * 64 + frm


def decode_move(index: int, board: chess.Board) -> chess.Move:
    """Inverse of encode_move for the side to move in `board`.

    Pawn moves to the last rank via a queen-like move type become queen promotions.
    The result is not guaranteed to be legal – callers mask with legal moves.
    """
    mtype, frm = divmod(int(index), 64)
    if mtype < 56:
        d, dist = divmod(mtype, 7)
        dr, df = QUEEN_DIRS[d]
        dr, df = dr * (dist + 1), df * (dist + 1)
        promo = None
    elif mtype < 64:
        dr, df = KNIGHT_DIRS[mtype - 56]
        promo = None
    else:
        p, d = divmod(mtype - 64, 3)
        dr, df = 1, d - 1
        promo = UNDERPROMO_PIECES[p]
    fr, ff = frm >> 3, frm & 7
    tr, tf = fr + dr, ff + df
    if not (0 <= tr < 8 and 0 <= tf < 8):
        raise ValueError(f"policy index {index} leaves the board")
    to = tr * 8 + tf
    real_from, real_to = frm, to
    if board.turn == chess.BLACK:
        real_from, real_to = mirror_square(frm), mirror_square(to)
    if promo is None and tr == 7 and board.piece_type_at(real_from) == chess.PAWN:
        promo = chess.QUEEN
    return chess.Move(real_from, real_to, promotion=promo)


def legal_move_indices(board: chess.Board) -> tuple[list[chess.Move], np.ndarray]:
    moves = list(board.legal_moves)
    idx = np.array([encode_move(m, board.turn) for m in moves], dtype=np.int64)
    return moves, idx


# --------------------------------------------------------------------------- boards

def board_to_compact(board: chess.Board, repetition: bool | None = None):
    """Return (mailbox uint8[64], flags, ep, halfmove) for the side to move.

    mailbox codes: 0 empty, 1..6 our P..K, 7..12 their P..K (mirrored frame).
    `repetition`: whether the current position occurred earlier in the game. If None
    it is computed with python-chess (needs the move stack).
    """
    us = board.turn
    flip = us == chess.BLACK
    mailbox = np.zeros(64, dtype=np.uint8)
    for pt in range(1, 7):
        for color, offset in ((us, 0), (not us, 6)):
            bb = board.pieces_mask(pt, color)
            while bb:
                sq = (bb & -bb).bit_length() - 1
                bb &= bb - 1
                mailbox[sq ^ 56 if flip else sq] = pt + offset
    flags = 0
    if board.has_kingside_castling_rights(us):
        flags |= F_OUR_OO
    if board.has_queenside_castling_rights(us):
        flags |= F_OUR_OOO
    if board.has_kingside_castling_rights(not us):
        flags |= F_THEIR_OO
    if board.has_queenside_castling_rights(not us):
        flags |= F_THEIR_OOO
    if repetition is None:
        repetition = board.is_repetition(2)
    if repetition:
        flags |= F_REPETITION
    ep = EP_NONE
    if board.ep_square is not None and board.has_legal_en_passant():
        ep = board.ep_square ^ 56 if flip else board.ep_square
    halfmove = min(board.halfmove_clock, 255)
    return mailbox, flags, ep, halfmove


def compact_to_planes(mailbox: np.ndarray, flags: np.ndarray, ep: np.ndarray,
                      halfmove: np.ndarray) -> np.ndarray:
    """Vectorised expansion: mailbox (N,64) uint8, flags/ep/halfmove (N,) -> (N,20,8,8) float32."""
    mailbox = np.asarray(mailbox)
    n = mailbox.shape[0]
    planes = np.zeros((n, NUM_PLANES, 64), dtype=np.float32)
    rows, sqs = np.nonzero(mailbox)
    planes[rows, mailbox[rows, sqs].astype(np.int64) - 1, sqs] = 1.0
    flags = np.asarray(flags).astype(np.int64)
    planes[:, P_REPETITION, :] = ((flags & F_REPETITION) != 0)[:, None]
    for i, bit in enumerate((F_OUR_OO, F_OUR_OOO, F_THEIR_OO, F_THEIR_OOO)):
        planes[:, P_CASTLING + i, :] = ((flags & bit) != 0)[:, None]
    ep = np.asarray(ep).astype(np.int64)
    has_ep = ep != EP_NONE
    planes[np.nonzero(has_ep)[0], P_EP, ep[has_ep]] = 1.0
    planes[:, P_HALFMOVE, :] = np.minimum(np.asarray(halfmove, dtype=np.float32) / 100.0, 1.0)[:, None]
    planes[:, P_ONES, :] = 1.0
    return planes.reshape(n, NUM_PLANES, 8, 8)


def board_to_planes(board: chess.Board, repetition: bool | None = None) -> np.ndarray:
    """Single python-chess board -> (20, 8, 8) float32."""
    mb, fl, ep, hm = board_to_compact(board, repetition)
    return compact_to_planes(mb[None], np.array([fl]), np.array([ep]), np.array([hm]))[0]
