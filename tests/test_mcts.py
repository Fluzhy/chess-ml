import random

import chess
import numpy as np
import pytest

from engine.evaluator import terminal_value
from engine.mcts import MCTS, SearchConfig, choose_move


class UniformEvaluator:
    """Network stand-in: uniform policy, 'draw' value. Search must find tactics on its own."""
    evals = 0

    def raw(self, planes):
        n = len(planes)
        self.evals += n
        return np.zeros((n, 4672), np.float32), np.tile(np.array([[0.0, 1.0, 0.0]], np.float32), (n, 1))


def test_terminal_rules():
    assert terminal_value(chess.Board()) is None
    # checkmate (fool's mate): side to move lost
    b = chess.Board()
    for m in ["f2f3", "e7e5", "g2g4", "d8h4"]:
        b.push_uci(m)
    assert terminal_value(b) == -1.0
    # stalemate
    assert terminal_value(chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")) == 0.0
    # insufficient material
    assert terminal_value(chess.Board("8/8/4k3/8/8/2K5/8/6B1 w - - 0 1")) == 0.0
    # 50-move rule
    assert terminal_value(chess.Board("8/8/4k3/8/8/2K5/8/6R1 w - - 100 80")) == 0.0
    assert terminal_value(chess.Board("8/8/4k3/8/8/2K5/8/6R1 w - - 99 80")) is None
    # checkmate takes precedence over the 50-move rule
    assert terminal_value(chess.Board("R5k1/5ppp/8/8/8/8/8/6K1 b - - 100 80")) == -1.0
    # threefold repetition
    b = chess.Board()
    for _ in range(2):
        for m in ["g1f3", "g8f6", "f3g1", "f6g8"]:
            assert terminal_value(b) is None
            b.push_uci(m)
    assert terminal_value(b) == 0.0


def test_terminal_matches_python_chess_on_random_games():
    rng = random.Random(1)
    for _ in range(60):
        b = chess.Board()
        while True:
            t = terminal_value(b)
            expected_over = (b.is_checkmate() or b.is_stalemate() or b.is_insufficient_material()
                             or b.halfmove_clock >= 100 or b.is_repetition(3))
            assert (t is not None) == expected_over
            if t is not None:
                assert t == (-1.0 if b.is_checkmate() else 0.0)
                break
            b.push(rng.choice(list(b.legal_moves)))


@pytest.mark.parametrize("fen,mate", [
    ("6k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", "a1a8"),            # back-rank mate
    ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "h5f7"),  # scholar's mate
    ("6K1/8/8/8/8/8/5PPP/r5k1 b - - 0 1", None),                 # black to move, no mate: just legal
])
def test_finds_mate_in_one(fen, mate):
    b = chess.Board(fen)
    stack_before, fen_before = len(b.move_stack), b.fen()
    res = MCTS(UniformEvaluator(), SearchConfig(simulations=400, batch_size=8)).search(b)
    assert b.fen() == fen_before and len(b.move_stack) == stack_before, "search must restore the board"
    assert res.move in b.legal_moves
    assert int(res.visits.sum()) == 400
    if mate:
        assert res.move.uci() == mate
        assert res.q > 0.9


def test_avoids_stalemate_and_takes_mate():
    # K+Q vs K: several queen moves stalemate (e.g. Qc7), several mate (Qb7#, Qc8#).
    b = chess.Board("k7/8/1KQ5/8/8/8/8/8 w - - 0 1")
    res = MCTS(UniformEvaluator(), SearchConfig(simulations=600)).search(b)
    b.push(res.move)
    assert b.is_checkmate(), f"expected mate, played {res.move}"


def test_defends_against_mate():
    # Black to move must stop Qxf7#. With a uniform "network" there are no hints, so we turn
    # off the first-play-urgency reduction to make the search try every reply at least once.
    b = chess.Board("r1bqkbnr/pppp1ppp/2n5/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR b KQkq - 3 3")
    res = MCTS(UniformEvaluator(), SearchConfig(simulations=4000, fpu_reduction=0.0)).search(b)
    b.push(res.move)
    qxf7 = chess.Move.from_uci("h5f7")
    if qxf7 in b.legal_moves:
        b.push(qxf7)
        assert not b.is_checkmate(), f"{res.move} allows Qxf7#"


def test_terminal_root_and_temperature():
    b = chess.Board("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    res = MCTS(UniformEvaluator(), SearchConfig(simulations=10)).search(b)
    assert res.move is None and res.q == 0.0
    b = chess.Board()
    res = MCTS(UniformEvaluator(), SearchConfig(simulations=50)).search(b)
    rng = np.random.default_rng(0)
    assert all(choose_move(res, 1.0, rng) in b.legal_moves for _ in range(20))
    assert res.pv and res.pv[0] == res.move
    assert len(res.top(3)) == 3


def test_dirichlet_noise_changes_priors():
    b = chess.Board()
    res = MCTS(UniformEvaluator(), SearchConfig(simulations=20, dirichlet_frac=0.25),
               rng=np.random.default_rng(0)).search(b)
    assert not np.allclose(res.priors, res.priors[0])
