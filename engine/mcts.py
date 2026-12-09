"""PUCT Monte Carlo Tree Search guided by the policy/value network.

Each node stores, for each legal move i:  prior P[i], visit count N[i] and total value W[i]
(from the point of view of the player choosing at that node). Selection:

    a* = argmax_i  Q[i] + c(N) * P[i] * sqrt(sum N) / (1 + N[i])
    Q[i] = W[i] / N[i]    (unvisited: first-play-urgency = node value - fpu_reduction)
    c(N) = c_init + log((sum N + c_base + 1) / c_base)            (AlphaZero)

Leaves are evaluated in small batches; "virtual loss" keeps the simulations of one batch on
different paths. Terminal positions (mate, stalemate, insufficient material, 50-move rule,
threefold repetition) get their exact value instead of a network evaluation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import chess
import numpy as np

from engine.encoding import board_to_compact, compact_to_planes, encode_move
from engine.evaluator import Evaluator, softmax_masked, terminal_value


@dataclass
class SearchConfig:
    simulations: int = 200
    batch_size: int = 8
    c_init: float = 1.25
    c_base: float = 19652.0
    fpu_reduction: float = 0.25
    dirichlet_alpha: float = 0.3
    dirichlet_frac: float = 0.0      # > 0 only for self-play exploration
    virtual_loss: float = 1.0


class Node:
    __slots__ = ("moves", "P", "N", "W", "children", "value", "terminal", "wdl", "pending")

    def __init__(self):
        self.moves = None      # list[chess.Move] once expanded
        self.P = self.N = self.W = None
        self.children = None
        self.value = 0.0       # network (or terminal) value for the side to move here
        self.terminal = None   # exact value if game over
        self.wdl = None
        self.pending = False

    @property
    def expanded(self):
        return self.moves is not None

    def expand(self, moves, priors, value, wdl=None):
        self.moves = moves
        self.P = np.asarray(priors, dtype=np.float64)
        self.N = np.zeros(len(moves), dtype=np.float64)
        self.W = np.zeros(len(moves), dtype=np.float64)
        self.children = [None] * len(moves)
        self.value = float(value)
        self.wdl = wdl
        self.pending = False


@dataclass
class SearchResult:
    move: chess.Move | None
    moves: list = field(default_factory=list)       # legal moves at the root
    visits: np.ndarray | None = None
    priors: np.ndarray | None = None
    q: float = 0.0                                   # search value for side to move, in [-1, 1]
    wdl: np.ndarray | None = None                    # raw network WDL at the root
    pv: list = field(default_factory=list)
    simulations: int = 0

    def top(self, k=5):
        order = np.argsort(-self.visits)[:k]
        tot = max(self.visits.sum(), 1)
        return [(self.moves[i], int(self.visits[i]), float(self.visits[i] / tot), float(self.priors[i])) for i in order]


class MCTS:
    def __init__(self, evaluator: Evaluator, config: SearchConfig | None = None, rng=None):
        self.ev = evaluator
        self.cfg = config or SearchConfig()
        self.rng = rng or np.random.default_rng()

    # ------------------------------------------------------------------ helpers
    def _c(self, n):
        return self.cfg.c_init + math.log((n + self.cfg.c_base + 1) / self.cfg.c_base)

    def _select(self, node: Node) -> int:
        n = node.N.sum()
        visited = node.N > 0
        fpu = node.value - self.cfg.fpu_reduction
        q = np.where(visited, node.W / np.maximum(node.N, 1), fpu)
        u = self._c(n) * node.P * math.sqrt(max(n, 1)) / (1 + node.N)
        return int(np.argmax(q + u))

    def _evaluate_boards(self, boards_legal):
        """boards_legal: list of (compact tuple, legal moves, turn). Returns list of (priors, value, wdl)."""
        comp = [c for c, _, _ in boards_legal]
        planes = compact_to_planes(np.stack([c[0] for c in comp]), np.array([c[1] for c in comp]),
                                   np.array([c[2] for c in comp]), np.array([c[3] for c in comp]))
        logits, wdl = self.ev.raw(planes)
        out = []
        for i, (_, legal, turn) in enumerate(boards_legal):
            idx = np.array([encode_move(m, turn) for m in legal], dtype=np.int64)
            pri = softmax_masked(logits[i], idx)
            out.append((pri, float(wdl[i, 0] - wdl[i, 2]), wdl[i]))
        return out

    def _expand_root(self, board: chess.Board) -> Node | None:
        root = Node()
        legal = list(board.legal_moves)
        t = terminal_value(board, legal)
        if t is not None:
            root.terminal = t
            root.value = t
            return root
        (pri, v, wdl), = self._evaluate_boards([(board_to_compact(board), legal, board.turn)])
        root.expand(legal, pri, v, wdl)
        if self.cfg.dirichlet_frac > 0 and len(legal) > 1:
            noise = self.rng.dirichlet([self.cfg.dirichlet_alpha] * len(legal))
            root.P = (1 - self.cfg.dirichlet_frac) * root.P + self.cfg.dirichlet_frac * noise
        return root

    @staticmethod
    def _backup(path, value, vl):
        """path: [(node, child_index)] from root to the leaf's parent; value: for side to move at leaf."""
        for node, i in reversed(path):
            value = -value                      # now from the chooser's point of view
            node.W[i] += value + vl
            # visit count already incremented during selection (virtual loss)

    # ------------------------------------------------------------------ search
    def search(self, board: chess.Board, simulations: int | None = None, root: Node | None = None) -> SearchResult:
        sims = simulations if simulations is not None else self.cfg.simulations
        root = root if root is not None and root.expanded else self._expand_root(board)
        if root.terminal is not None:
            return SearchResult(move=None, q=root.terminal, simulations=0)
        vl = self.cfg.virtual_loss
        done = 0
        while done < sims:
            pending = []   # (path, leaf node, compact, legal, turn)
            want = min(self.cfg.batch_size, sims - done)
            for _ in range(want):
                node, path, depth = root, [], 0
                collided = False
                while True:
                    i = self._select(node)
                    node.N[i] += 1
                    node.W[i] -= vl
                    path.append((node, i))
                    board.push(node.moves[i])
                    depth += 1
                    child = node.children[i]
                    if child is None:
                        child = Node()
                        node.children[i] = child
                        legal = list(board.legal_moves)
                        t = terminal_value(board, legal)
                        if t is not None:
                            child.terminal = t
                            child.value = t
                            self._backup(path, t, vl)
                            done += 1
                        else:
                            child.pending = True
                            pending.append((path, child, board_to_compact(board), legal, board.turn))
                        break
                    if child.terminal is not None:
                        self._backup(path, child.terminal, vl)
                        done += 1
                        break
                    if child.pending:
                        collided = True
                        break
                    node = child
                for _ in range(depth):
                    board.pop()
                if collided:
                    # undo the virtual loss of this path and evaluate what we have
                    for n_, i_ in path:
                        n_.N[i_] -= 1
                        n_.W[i_] += vl
                    break
            if pending:
                results = self._evaluate_boards([(c, l, t) for _, _, c, l, t in pending])
                for (path, leaf, _, legal, _), (pri, v, wdl) in zip(pending, results):
                    leaf.expand(legal, pri, v, wdl)
                    self._backup(path, v, vl)
                    done += 1
        return self._result(root, done)

    def _result(self, root: Node, sims: int) -> SearchResult:
        visits = root.N.copy()
        best = int(np.lexsort((-root.P, -visits))[0])   # most visits, ties -> higher prior
        n = visits.sum()
        q = float(root.W.sum() / n) if n else root.value
        pv, node = [], root
        while node is not None and node.expanded and node.N.sum() > 0:
            i = int(np.argmax(node.N))
            pv.append(node.moves[i])
            node = node.children[i]
        return SearchResult(move=root.moves[best], moves=root.moves, visits=visits, priors=root.P.copy(),
                            q=q, wdl=root.wdl, pv=pv, simulations=sims)


def choose_move(result: SearchResult, temperature: float = 0.0, rng=None) -> chess.Move:
    """Pick the most visited move (temperature 0) or sample proportional to visits^(1/T)."""
    if temperature <= 0 or result.visits.sum() == 0:
        return result.move
    rng = rng or np.random.default_rng()
    p = result.visits ** (1.0 / temperature)
    p /= p.sum()
    return result.moves[int(rng.choice(len(p), p=p))]
