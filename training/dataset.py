"""In-memory dataset of compact positions + on-device expansion to input planes.

Positions are kept compact (~70 bytes each) in RAM; each batch is expanded to the
(N, 20, 8, 8) float planes on the training device, so the CPU<->GPU transfer is tiny.
`planes_torch` must stay identical to engine.encoding.compact_to_planes (tested).
"""
from __future__ import annotations

import glob
import os

import numpy as np
import torch
import torch.nn.functional as F

from engine.encoding import EP_NONE, F_OUR_OO, F_OUR_OOO, F_REPETITION, F_THEIR_OO, F_THEIR_OOO

FIELDS = ("mailbox", "flags", "ep", "halfmove", "move", "result")
_FLAG_BITS = (F_REPETITION, F_OUR_OO, F_OUR_OOO, F_THEIR_OO, F_THEIR_OOO)  # planes 12..16


def load_split(data_dir: str, split: str, max_positions: int | None = None) -> dict[str, torch.Tensor]:
    files = sorted(glob.glob(os.path.join(data_dir, split, "shard_*.npz")))
    if not files:
        raise FileNotFoundError(f"no shards in {os.path.join(data_dir, split)}")
    parts = {k: [] for k in FIELDS}
    total = 0
    for f in files:
        z = np.load(f)
        for k in FIELDS:
            parts[k].append(z[k])
        total += len(z["move"])
        if max_positions and total >= max_positions:
            break
    out = {}
    for k, v in parts.items():
        a = np.concatenate(v)
        if max_positions:
            a = a[:max_positions]
        if k == "move":
            a = a.astype(np.int32)  # uint16 has poor torch support
        out[k] = torch.from_numpy(a)
    return out


def planes_torch(mailbox: torch.Tensor, flags: torch.Tensor, ep: torch.Tensor, halfmove: torch.Tensor) -> torch.Tensor:
    """(N,64) uint8, (N,) uint8 x3 -> (N,20,8,8) float32 on the same device."""
    n = mailbox.shape[0]
    dev = mailbox.device
    pieces = F.one_hot(mailbox.long(), 13)[..., 1:].permute(0, 2, 1).float()            # (N,12,64)
    bits = torch.tensor(_FLAG_BITS, device=dev)
    fl = ((flags.long()[:, None] & bits) != 0).float()[:, :, None].expand(n, 5, 64)     # (N,5,64)
    ep_l = ep.long()
    ep_l = torch.where(ep_l == EP_NONE, torch.full_like(ep_l, 64), ep_l)
    ep_plane = F.one_hot(ep_l, 65)[:, None, :64].float()                                # (N,1,64)
    hm = (halfmove.float() / 100.0).clamp(max=1.0)[:, None, None].expand(n, 1, 64)
    ones = torch.ones(n, 1, 64, device=dev)
    return torch.cat([pieces, fl, ep_plane, hm, ones], dim=1).view(n, 20, 8, 8)


def wdl_target(result: torch.Tensor) -> torch.Tensor:
    """+1 (win) -> 0, 0 (draw) -> 1, -1 (loss) -> 2."""
    return (1 - result.long())


class BatchIterator:
    """Endless shuffled batches (reshuffled every epoch) of compact tensors."""

    def __init__(self, data: dict[str, torch.Tensor], batch_size: int, seed: int = 0, epoch: int = 0, offset: int = 0):
        self.data, self.bs = data, batch_size
        self.n = len(data["move"])
        self.epoch, self.pos = epoch, offset
        self.seed = seed
        self._perm()

    def _perm(self):
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        self.perm = torch.randperm(self.n, generator=g)

    def state(self):
        return dict(epoch=self.epoch, offset=self.pos)

    def __next__(self):
        if self.pos + self.bs > self.n:
            self.epoch += 1
            self.pos = 0
            self._perm()
        idx = self.perm[self.pos:self.pos + self.bs]
        self.pos += self.bs
        return {k: v[idx] for k, v in self.data.items()}
