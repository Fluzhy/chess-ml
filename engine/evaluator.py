"""Neural-network position evaluator for search: board -> (legal moves, priors, WDL).

Backends: a PyTorch checkpoint (.pt) or an ONNX model (.onnx, via onnxruntime).
"""
from __future__ import annotations

import chess
import numpy as np

from engine.encoding import board_to_compact, compact_to_planes, legal_move_indices


def terminal_value(board: chess.Board, legal: list | None = None):
    """Game-theoretic value for the side to move if the game is over, else None.

    Rules applied (as Lichess does, automatically): checkmate, stalemate, insufficient
    material, 50-move rule (100 half-moves without capture/pawn move), threefold repetition.
    Checkmate takes precedence over the 50-move rule.
    """
    if legal is None:
        legal = list(board.legal_moves)
    if not legal:
        return -1.0 if board.is_check() else 0.0
    if board.is_insufficient_material() or board.halfmove_clock >= 100 or board.is_repetition(3):
        return 0.0
    return None


def softmax_masked(logits: np.ndarray, idx: np.ndarray) -> np.ndarray:
    x = logits[idx].astype(np.float64)
    x -= x.max()
    e = np.exp(x)
    return (e / e.sum()).astype(np.float32)


class Evaluator:
    def __init__(self, path: str, device: str = "cpu", threads: int | None = None):
        self.path = path
        if path.endswith(".onnx"):
            import onnxruntime as ort
            so = ort.SessionOptions()
            if threads:
                so.intra_op_num_threads = threads
            self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
            self.backend = "onnx"
        else:
            import torch
            from training.export_onnx import load_checkpoint
            if threads:
                torch.set_num_threads(threads)
            self.model, ck = load_checkpoint(path, device)
            self.model.to(device)
            self.device = device
            self.backend = "torch"
        self.evals = 0

    def raw(self, planes: np.ndarray):
        """planes (N,20,8,8) -> policy logits (N,4672), wdl probs (N,3)."""
        self.evals += len(planes)
        if self.backend == "onnx":
            p, w = self.sess.run(None, {"planes": planes.astype(np.float32)})
            return p, w
        import torch
        with torch.no_grad():
            p, v = self.model(torch.from_numpy(planes).to(self.device))
            return p.float().cpu().numpy(), torch.softmax(v.float(), 1).cpu().numpy()

    def evaluate(self, board: chess.Board, legal: list | None = None):
        """Returns (moves, priors, wdl) for the side to move."""
        return self.evaluate_batch([board], [legal])[0]

    def evaluate_batch(self, boards, legals=None):
        legals = legals or [None] * len(boards)
        comp = [board_to_compact(b) for b in boards]
        planes = compact_to_planes(np.stack([c[0] for c in comp]), np.array([c[1] for c in comp]),
                                   np.array([c[2] for c in comp]), np.array([c[3] for c in comp]))
        logits, wdl = self.raw(planes)
        out = []
        for i, b in enumerate(boards):
            moves, idx = legal_move_indices(b) if legals[i] is None else (legals[i], None)
            if idx is None:
                from engine.encoding import encode_move
                idx = np.array([encode_move(m, b.turn) for m in moves], dtype=np.int64)
            priors = softmax_masked(logits[i], idx) if len(moves) else np.zeros(0, np.float32)
            out.append((moves, priors, wdl[i]))
        return out
