import numpy as np
import torch

from engine import encoding as E
from engine.model import ChessNet
from tests.test_encoding import SPECIAL_FENS, random_positions
from training.dataset import planes_torch, wdl_target
from training.train import lr_at
import chess


def test_planes_torch_matches_numpy():
    boards = random_positions(200, seed=7) + [chess.Board(f) for f in SPECIAL_FENS]
    comp = [E.board_to_compact(b) for b in boards]
    mb = np.stack([c[0] for c in comp])
    fl = np.array([c[1] for c in comp], np.uint8)
    ep = np.array([c[2] for c in comp], np.uint8)
    hm = np.array([c[3] for c in comp], np.uint8)
    ref = E.compact_to_planes(mb, fl, ep, hm)
    got = planes_torch(torch.from_numpy(mb), torch.from_numpy(fl), torch.from_numpy(ep), torch.from_numpy(hm))
    np.testing.assert_array_equal(got.numpy(), ref)


def test_model_shapes():
    m = ChessNet(2, 16).eval()
    p, v = m(torch.zeros(3, 20, 8, 8))
    assert p.shape == (3, 4672) and v.shape == (3, 3)


def test_wdl_target_and_lr():
    assert wdl_target(torch.tensor([1, 0, -1], dtype=torch.int8)).tolist() == [0, 1, 2]
    assert lr_at(0, 100, 1.0, 10) == 0.1
    assert abs(lr_at(10, 100, 1.0, 10) - 1.0) < 1e-9
    assert abs(lr_at(100, 100, 1.0, 10) - 0.02) < 1e-9
