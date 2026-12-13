"""Mixture comparison as fitted by ``scripts/build_mixture_space.py`` (journal E-027).

What ships is small and readable: the mean and spread of the 138 note probabilities
over the molecules of the DREAM training mixtures, the line from cosine distance to
the people's scale, the people's own distances (for "closer than N% of pairs") and
the cross-validated error. A mixture is the mean of its molecules' standardized
vectors; two mixtures are compared by the cosine between those means.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np

MIXTURES_FILE = "mixtures.json"


class StandardizedMeanSpace:
    """``MixtureSpace`` over the parameters in ``mixtures.json``."""

    def __init__(
        self,
        *,
        mean: Sequence[float],
        spread: Sequence[float],
        slope: float,
        intercept: float,
        people: Sequence[float],
        typical_error: float,
    ) -> None:
        self._mean = np.asarray(mean, dtype=np.float64)
        self._spread = np.asarray(spread, dtype=np.float64)
        if self._mean.shape != self._spread.shape or self._mean.ndim != 1:
            raise ValueError("mixture space: mean and spread disagree; the file is corrupt")
        self._slope, self._intercept = float(slope), float(intercept)
        self._people = np.sort(np.asarray(people, dtype=np.float64))
        if self._people.size == 0:
            raise ValueError("mixture space: no rated pairs to compare against")
        self.typical_error = float(typical_error)

    @classmethod
    def from_file(cls, path: Path) -> StandardizedMeanSpace:
        data = json.loads(path.read_text(encoding="utf-8"))
        return cls(
            **{
                k: data[k]
                for k in ("mean", "spread", "slope", "intercept", "people", "typical_error")
            }
        )

    def _mixture(self, embeddings: Sequence[Sequence[float]]) -> np.ndarray:
        stack = np.asarray(embeddings, dtype=np.float64)
        if stack.ndim != 2 or stack.shape[0] == 0 or stack.shape[1] != self._mean.size:
            raise ValueError(
                f"mixture space expects {self._mean.size}-dimensional embeddings of at least "
                f"one molecule, got shape {stack.shape}: space and model are out of step"
            )
        return ((stack - self._mean) / self._spread).mean(axis=0)

    def distance(
        self, first: Sequence[tuple[float, ...]], second: Sequence[tuple[float, ...]]
    ) -> float:
        a, b = self._mixture(first), self._mixture(second)
        norms = float(np.linalg.norm(a) * np.linalg.norm(b))
        cosine = float(a @ b) / norms if norms > 0 else 1.0
        # The line was fitted on cosine distances; clip only the people's scale ends.
        return float(np.clip(self._slope * (1.0 - cosine) + self._intercept, 0.0, 1.0))

    def more_distant_share(self, distance: float) -> float:
        return float(
            1.0 - np.searchsorted(self._people, distance, side="right") / self._people.size
        )


__all__ = ["MIXTURES_FILE", "StandardizedMeanSpace"]
