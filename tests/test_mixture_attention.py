"""Learned pooling for mixtures (step 4.4): it must start exactly at the plain mean.

The point of the design is that every learned pooling begins as the step 4.2 entry
and has to earn each change; if that stops being true, the comparison with the plain
mean in journal E-030 means nothing.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from sillage.research.mixture_attention import Batch, Pooling, fit  # noqa: E402
from sillage.research.mixtures import cosine_distances  # noqa: E402

RNG = np.random.default_rng(0)
VECTORS = {f"m{i}": RNG.normal(size=6) for i in range(8)}
MIXTURES = {"a": ("m0", "m1", "m2"), "b": ("m3", "m4"), "c": ("m5", "m6", "m7", "m0"), "d": ("m1",)}
PAIRS = pd.DataFrame({"mixture_1": ["a", "a", "b", "c"], "mixture_2": ["b", "c", "d", "d"]})


def raw(pooling: Pooling) -> np.ndarray:
    batch = Batch.build(MIXTURES, VECTORS)
    a, b = batch.pairs(PAIRS.mixture_1, PAIRS.mixture_2)
    with torch.no_grad():
        pooled = pooling(batch.x, batch.mask)
        return (1 - torch.cosine_similarity(pooled[a], pooled[b], dim=-1)).numpy()


@pytest.mark.parametrize("kind", ["mean", "pool"])
def test_untrained_pooling_is_the_plain_mean(kind: str) -> None:
    expected = cosine_distances(PAIRS, MIXTURES, VECTORS)
    assert raw(Pooling(kind, 6)) == pytest.approx(expected, abs=1e-5)


def test_self_attention_with_uniform_weights_keeps_the_plain_cosine() -> None:
    pooling = Pooling("self", 6)
    with torch.no_grad():
        pooling.q.zero_()
        pooling.gamma.fill_(2.5)
    assert raw(pooling) == pytest.approx(cosine_distances(PAIRS, MIXTURES, VECTORS), abs=1e-5)


def test_padding_never_reaches_the_pooled_vector() -> None:
    """Mixture d has one molecule and three padded slots: its vector is that molecule."""
    batch = Batch.build(MIXTURES, VECTORS)
    for kind in ("pool", "self"):
        pooling = Pooling(kind, 6)
        with torch.no_grad():
            for p in pooling.parameters():
                p.add_(0.3)
            pooled = pooling(batch.x, batch.mask)[batch.index["d"]].numpy()
        direction = pooled / np.linalg.norm(pooled)
        expected = VECTORS["m1"] / np.linalg.norm(VECTORS["m1"])
        assert direction == pytest.approx(expected, abs=1e-5)


def test_a_strong_penalty_gives_back_the_plain_mean() -> None:
    batch = Batch.build(MIXTURES, VECTORS)
    distance = np.array([0.3, 0.6, 0.5, 0.7])
    plain = fit("mean", batch, PAIRS.mixture_1, PAIRS.mixture_2, distance, penalty=0.0)
    pooled = fit("pool", batch, PAIRS.mixture_1, PAIRS.mixture_2, distance, penalty=100.0)
    assert pooled.predict(batch, PAIRS.mixture_1, PAIRS.mixture_2) == pytest.approx(
        plain.predict(batch, PAIRS.mixture_1, PAIRS.mixture_2), abs=1e-3
    )


def test_a_mixture_without_vectors_is_an_error() -> None:
    with pytest.raises(ValueError, match="no molecule"):
        Batch.build({"x": ("unknown",)}, VECTORS)
