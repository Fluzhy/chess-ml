import random

import chess
import numpy as np
import pytest

from engine import encoding as E


def random_positions(n=300, seed=0, max_plies=120):
    """Positions from random games (covers castling, ep, promotions, both colours)."""
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randrange(max_plies)):
            moves = list(b.legal_moves)
            if not moves:
                break
            # bias towards pawn pushes so promotions happen often
            pawn = [m for m in moves if b.piece_type_at(m.from_square) == chess.PAWN]
            b.push(rng.choice(pawn if pawn and rng.random() < 0.4 else moves))
        out.append(b)
    return out


SPECIAL_FENS = [
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R w KQkq - 0 1",          # castling both sides
    "r3k2r/pppppppp/8/8/8/8/PPPPPPPP/R3K2R b KQkq - 0 1",
    "4k3/1P6/8/8/8/8/6p1/4K3 w - - 0 1",                            # promotions
    "4k3/1P6/8/8/8/8/6p1/4K3 b - - 0 1",
    "2r1k3/1P6/8/8/8/8/8/4K3 w - - 0 1",                            # promotion with captures
    "rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3",  # en passant (legal)
    "rnbqkbnr/pppp1ppp/8/8/3Pp3/8/PPP1PPPP/RNBQKBNR b KQkq d3 0 2",   # black ep
    "8/8/8/8/k2Pp2Q/8/8/4K3 b - d3 0 1",                            # ep pseudo-legal but illegal (pin)
]


def all_test_boards():
    return random_positions() + [chess.Board(f) for f in SPECIAL_FENS]


def test_policy_size():
    assert E.POLICY_SIZE == 4672


@pytest.mark.parametrize("board", all_test_boards())
def test_move_roundtrip(board):
    moves, idx = E.legal_move_indices(board)
    assert len(set(idx.tolist())) == len(moves), "two legal moves share a policy index"
    assert ((idx >= 0) & (idx < E.POLICY_SIZE)).all()
    for m, i in zip(moves, idx):
        assert E.decode_move(int(i), board) == m


def test_specific_indices():
    b = chess.Board()
    # e2e4: from e2 (12), N direction (0), distance 2 -> type 1
    assert E.encode_move(chess.Move.from_uci("e2e4"), chess.WHITE) == 1 * 64 + 12
    # g1f3: knight (dr=2, df=-1) is KNIGHT_DIRS[7] -> type 63
    assert E.encode_move(chess.Move.from_uci("g1f3"), chess.WHITE) == 63 * 64 + 6
    # black e7e5 mirrors to e2e4
    assert E.encode_move(chess.Move.from_uci("e7e5"), chess.BLACK) == 1 * 64 + 12
    # castling is encoded as the king's two-square move: e1g1 -> E (2), dist 2 -> type 15
    assert E.encode_move(chess.Move.from_uci("e1g1"), chess.WHITE) == 15 * 64 + 4
    # under-promotion b7a8=N : capture-left knight -> type 64 + 0*3 + 0
    assert E.encode_move(chess.Move.from_uci("b7a8n"), chess.WHITE) == 64 * 64 + 49
    # queen promotion uses the queen-like move type
    assert E.encode_move(chess.Move.from_uci("b7b8q"), chess.WHITE) == E.encode_move(chess.Move.from_uci("b7b8"), chess.WHITE)
    assert E.decode_move(E.encode_move(chess.Move.from_uci("b7b8q"), chess.WHITE),
                         chess.Board("4k3/1P6/8/8/8/8/8/4K3 w - - 0 1")).promotion == chess.QUEEN


@pytest.mark.parametrize("board", all_test_boards()[:150])
def test_colour_symmetry(board):
    """A position and its colour-flipped mirror must look identical to the network."""
    mirrored = board.mirror()
    np.testing.assert_array_equal(E.board_to_planes(board, False), E.board_to_planes(mirrored, False))
    for m in board.legal_moves:
        mm = chess.Move(chess.square_mirror(m.from_square), chess.square_mirror(m.to_square), m.promotion)
        assert E.encode_move(m, board.turn) == E.encode_move(mm, mirrored.turn)


def test_start_position_planes():
    p = E.board_to_planes(chess.Board())
    assert p.shape == (20, 8, 8) and p.dtype == np.float32
    assert p[0, 1].sum() == 8 and p[0].sum() == 8          # our pawns on rank 2
    assert p[6, 6].sum() == 8 and p[6].sum() == 8          # their pawns on rank 7
    assert p[5, 0, 4] == 1                                 # our king e1
    assert p[11, 7, 4] == 1                                # their king e8
    assert (p[13:17] == 1).all()                           # all castling rights
    assert p[12].sum() == 0 and p[17].sum() == 0 and p[18].sum() == 0
    assert (p[19] == 1).all()
    # after 1.e4 black to move: board is mirrored, so black's pawns are "ours" on row 1
    b = chess.Board()
    b.push_uci("e2e4")
    q = E.board_to_planes(b)
    assert q[0, 1].sum() == 8
    assert q[6, 4, 4] == 1                                  # white e4 pawn seen from black: e5 (row 4)
    assert q[5, 0, 4] == 1                                  # black king e8 -> row 0
    assert q[17].sum() == 0                                 # no legal ep capture


def test_en_passant_plane():
    b = chess.Board(SPECIAL_FENS[5])  # white to move, f6 legal
    p = E.board_to_planes(b)
    assert p[17].sum() == 1 and p[17, 5, 5] == 1
    b = chess.Board(SPECIAL_FENS[6])  # black to move, ep on d3 -> mirrored d6
    p = E.board_to_planes(b)
    assert p[17].sum() == 1 and p[17, 5, 3] == 1
    b = chess.Board(SPECIAL_FENS[7])  # capture would expose king: no ep plane
    assert E.board_to_planes(b)[17].sum() == 0


def test_repetition_and_halfmove():
    b = chess.Board()
    for uci in ["g1f3", "g8f6", "f3g1", "f6g8"]:
        b.push_uci(uci)
    p = E.board_to_planes(b)
    assert (p[12] == 1).all()
    assert np.allclose(p[18], 0.04)
    b.push_uci("e2e4")
    assert E.board_to_planes(b)[12].sum() == 0
    b = chess.Board("4k3/8/8/8/8/8/8/4K2R w K - 150 100")
    assert np.allclose(E.board_to_planes(b)[18], 1.0)


def test_castling_planes_from_black_view():
    b = chess.Board("r3k3/8/8/8/8/8/8/4K2R b Kq - 0 1")
    p = E.board_to_planes(b)
    assert p[13].sum() == 0 and (p[14] == 1).all()   # black (us): no O-O, has O-O-O
    assert (p[15] == 1).all() and p[16].sum() == 0   # white (them): O-O only


def test_compact_batch_matches_single():
    boards = random_positions(50, seed=3)
    comp = [E.board_to_compact(b) for b in boards]
    batch = E.compact_to_planes(np.stack([c[0] for c in comp]), np.array([c[1] for c in comp]),
                                np.array([c[2] for c in comp]), np.array([c[3] for c in comp]))
    for b, p in zip(boards, batch):
        np.testing.assert_array_equal(p, E.board_to_planes(b))
