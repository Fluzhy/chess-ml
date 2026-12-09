"""Residual policy/value network (AlphaZero / Leela style, small enough for a phone)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.encoding import NUM_MOVE_TYPES, NUM_PLANES, POLICY_SIZE


class SqueezeExcite(nn.Module):
    def __init__(self, ch: int, ratio: int = 4):
        super().__init__()
        self.fc1 = nn.Linear(ch, ch // ratio)
        self.fc2 = nn.Linear(ch // ratio, 2 * ch)

    def forward(self, x):
        n, c = x.shape[:2]
        s = x.mean(dim=(2, 3))
        s = self.fc2(F.relu(self.fc1(s)))
        w, b = s.view(n, 2 * c, 1, 1).split(c, dim=1)
        return x * torch.sigmoid(w) + b


class ResBlock(nn.Module):
    def __init__(self, ch: int, se: bool):
        super().__init__()
        self.conv1 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(ch)
        self.conv2 = nn.Conv2d(ch, ch, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(ch)
        self.se = SqueezeExcite(ch) if se else None

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        if self.se is not None:
            y = self.se(y)
        return F.relu(x + y)


class ChessNet(nn.Module):
    """Input (N, 20, 8, 8) -> policy logits (N, 4672), WDL logits (N, 3) for the side to move."""

    def __init__(self, blocks: int = 6, filters: int = 64, se: bool = True):
        super().__init__()
        self.config = dict(blocks=blocks, filters=filters, se=se)
        self.stem = nn.Sequential(nn.Conv2d(NUM_PLANES, filters, 3, padding=1, bias=False),
                                  nn.BatchNorm2d(filters), nn.ReLU(inplace=True))
        self.tower = nn.Sequential(*[ResBlock(filters, se) for _ in range(blocks)])
        self.policy_head = nn.Sequential(
            nn.Conv2d(filters, filters, 3, padding=1, bias=False), nn.BatchNorm2d(filters), nn.ReLU(inplace=True),
            nn.Conv2d(filters, NUM_MOVE_TYPES, 1))
        self.value_conv = nn.Sequential(nn.Conv2d(filters, 32, 1, bias=False), nn.BatchNorm2d(32), nn.ReLU(inplace=True))
        self.value_fc = nn.Sequential(nn.Linear(32 * 64, 128), nn.ReLU(inplace=True), nn.Linear(128, 3))

    def forward(self, x):
        x = self.tower(self.stem(x))
        # (N, 73, 8, 8) -> (N, 4672): index = move_type*64 + rank*8 + file, matching encoding.py
        policy = self.policy_head(x).flatten(1)
        value = self.value_fc(self.value_conv(x).flatten(1))
        return policy, value


def build_model(config: dict) -> ChessNet:
    return ChessNet(**config)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


assert POLICY_SIZE == NUM_MOVE_TYPES * 64
