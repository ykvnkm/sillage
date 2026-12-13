"""Step 4.4: let a mixture learn how to pool its molecules (after POMMix).

Starts where step 4.2 ended: each molecule is its standardized vector of 138 note
probabilities, two mixtures are compared by the cosine of their pooled vectors, and a
line maps that to the people's scale. Only the pooling is learned:

- ``mean``: the plain mean, nothing learned; the step 4.2 entry, recomputed here as a
  check that this code path is the same method;
- ``pool``: attention pooling, weight_i = softmax(u . z_i) within the mixture. u = 0
  is the plain mean;
- ``self``: one head of self-attention between the molecules of a mixture, low rank,
  added to each molecule before the mean: h_i = z_i + gamma * sum_j a_ij z_j. With
  uniform attention the mean of h is (1 + gamma) times the plain mean, so the cosine
  is the plain one again: the model starts at step 4.2 and has to earn every change.

POMMix learns more than the pooling; with 730 pairs from 6 studies we learn the
pooling only, and an L2 penalty pulls it back
to the plain mean. Its strength is chosen inside the training folds.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from torch import nn

KINDS = ("mean", "pool", "self")
RANK = 8
STEPS = 300
LEARNING_RATE = 0.01


@dataclass(frozen=True)
class Batch:
    """Every mixture as a padded tensor, and pairs as indices into it."""

    x: torch.Tensor  # [mixtures, longest, notes]
    mask: torch.Tensor  # [mixtures, longest], True where a molecule is
    index: dict[str, int]

    @classmethod
    def build(cls, mixtures: dict[str, Sequence[str]], vectors: dict[str, np.ndarray]) -> Batch:
        keys = sorted(mixtures)
        rows = [[vectors[s] for s in mixtures[k] if s in vectors] for k in keys]
        if any(not r for r in rows):
            raise ValueError("a mixture has no molecule with a vector")
        longest, dim = max(map(len, rows)), len(next(iter(vectors.values())))
        x = np.zeros((len(keys), longest, dim), dtype=np.float32)
        mask = np.zeros((len(keys), longest), dtype=bool)
        for i, r in enumerate(rows):
            x[i, : len(r)] = r
            mask[i, : len(r)] = True
        return cls(torch.from_numpy(x), torch.from_numpy(mask), {k: i for i, k in enumerate(keys)})

    def pairs(self, first: Sequence[str], second: Sequence[str]) -> tuple[torch.Tensor, ...]:
        return (
            torch.tensor([self.index[k] for k in first]),
            torch.tensor([self.index[k] for k in second]),
        )


class Pooling(nn.Module):
    def __init__(self, kind: str, dim: int, seed: int = 0) -> None:
        super().__init__()
        if kind not in KINDS:
            raise ValueError(f"unknown pooling {kind!r}; known: {KINDS}")
        self.kind = kind
        generator = torch.Generator().manual_seed(seed)
        if kind == "pool":
            self.u = nn.Parameter(torch.zeros(dim))
        elif kind == "self":
            # Small, not zero: with q = k = 0 the gradient on both is zero forever.
            self.q = nn.Parameter(torch.randn(dim, RANK, generator=generator) * 0.01)
            self.k = nn.Parameter(torch.randn(dim, RANK, generator=generator) * 0.01)
            self.gamma = nn.Parameter(torch.tensor(1.0))

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if self.kind == "self":
            scores = (x @ self.q) @ (x @ self.k).transpose(1, 2) / RANK**0.5
            scores = scores.masked_fill(~mask[:, None, :], float("-inf"))
            x = x + self.gamma * torch.softmax(scores, dim=-1) @ x
        if self.kind == "pool":
            logits = (x @ self.u).masked_fill(~mask, float("-inf"))
            weights = torch.softmax(logits, dim=-1)
        else:
            weights = mask / mask.sum(dim=1, keepdim=True)
        return (weights[..., None] * x).sum(dim=1)

    def penalty(self) -> torch.Tensor:
        learned = [p for name, p in self.named_parameters() if name != "gamma"]
        return sum((p**2).sum() for p in learned) if learned else torch.tensor(0.0)


def cosine_distance(pooling: Pooling, batch: Batch, first, second) -> torch.Tensor:
    pooled = pooling(batch.x, batch.mask)
    return 1.0 - torch.cosine_similarity(pooled[first], pooled[second], dim=-1)


@dataclass
class Fitted:
    pooling: Pooling
    slope: float
    intercept: float

    def predict(self, batch: Batch, first: Sequence[str], second: Sequence[str]) -> np.ndarray:
        with torch.no_grad():
            raw = cosine_distance(self.pooling, batch, *batch.pairs(first, second))
        return (self.slope * raw + self.intercept).numpy().astype(np.float64)


def fit(
    kind: str,
    batch: Batch,
    first: Sequence[str],
    second: Sequence[str],
    distance: np.ndarray,
    *,
    penalty: float,
    seed: int = 0,
) -> Fitted:
    """Pooling and line fitted together on these pairs, full batch, fixed steps."""
    torch.manual_seed(seed)
    pooling = Pooling(kind, batch.x.shape[-1], seed)
    a, b = batch.pairs(first, second)
    target = torch.tensor(distance, dtype=torch.float32)

    with torch.no_grad():
        raw = cosine_distance(pooling, batch, a, b).numpy()
    slope0, intercept0 = np.polyfit(raw, distance, 1)
    slope = nn.Parameter(torch.tensor(float(slope0)))
    intercept = nn.Parameter(torch.tensor(float(intercept0)))

    learned = list(pooling.parameters())
    if learned:
        optimizer = torch.optim.Adam([*learned, slope, intercept], lr=LEARNING_RATE)
        for _ in range(STEPS):
            optimizer.zero_grad()
            predicted = slope * cosine_distance(pooling, batch, a, b) + intercept
            loss = ((predicted - target) ** 2).mean() + penalty * pooling.penalty()
            loss.backward()
            optimizer.step()
    # The line is refitted exactly at the end: Adam leaves it close, not at the optimum.
    with torch.no_grad():
        raw = cosine_distance(pooling, batch, a, b).numpy()
    slope_, intercept_ = np.polyfit(raw, distance, 1)
    return Fitted(pooling, float(slope_), float(intercept_))


__all__ = ["KINDS", "Batch", "Fitted", "Pooling", "fit"]
