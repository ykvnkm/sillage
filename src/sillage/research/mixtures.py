"""Scoring mixture-distance predictions the way the DREAM challenge scored them.

The 2024 scoring script (Sage-Bionetworks-Challenges/olfactory-mixtures-prediction,
evaluation/score.py at 2251fa4) computes two numbers over all test pairs: RMSE and
Pearson's r, and ranks teams by RMSE. Reproduced here rather than imported, with one
deliberate difference: predictions are matched to answers by mixture labels, never
by row order.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import pearsonr

KEYS = ["mixture_1", "mixture_2"]


def score(predicted: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    predicted, actual = np.asarray(predicted, float), np.asarray(actual, float)
    if predicted.shape != actual.shape or np.isnan(predicted).any():
        raise ValueError("predictions must cover every pair exactly once")
    rmse = float(np.sqrt(np.mean((predicted - actual) ** 2)))
    # A constant prediction has no correlation; the official script reports None.
    r = float(pearsonr(predicted, actual).statistic) if np.ptp(predicted) > 0 else float("nan")
    return {"rmse": rmse, "pearson": r}


def leaderboard(submissions: pd.DataFrame, answers: pd.DataFrame) -> pd.DataFrame:
    """Rank every entry of *submissions* (``team``, keys, ``predicted``) on *answers*.

    Raises ValueError when an entry misses a pair or predicts one twice.
    """
    rows = []
    for team, entry in submissions.groupby("team", sort=False):
        if entry.duplicated(KEYS).any():
            raise ValueError(f"{team}: a pair is predicted twice")
        joined = answers.merge(entry, how="left", on=KEYS)
        rows.append(
            {"team": team, **score(joined["predicted"].to_numpy(), joined["distance"].to_numpy())}
        )
    board = pd.DataFrame(rows).sort_values("rmse", ignore_index=True)
    board.insert(0, "rank", np.arange(1, len(board) + 1))
    return board


# --- Step 4.2: the embedding-average baseline -------------------------------------
#
# A mixture is the mean of its molecules' vectors; two mixtures are as different as
# the cosine distance between those means says, put on the people's scale by a line
# fitted on training pairs. No learning beyond the two coefficients of that line.


def mixture_vector(
    molecules: tuple[str, ...],
    vectors: dict[str, np.ndarray],
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Mean vector of the molecules the model has a vector for, weighted if asked.

    Molecules without one (outside the model's scope) are left out rather than
    guessed; a mixture with none left is an error, not a zero vector.
    """
    known = [s for s in molecules if s in vectors]
    if not known:
        raise ValueError(f"no molecule of the mixture has a vector: {molecules}")
    w = None if weights is None else [weights[s] for s in known]
    return np.average([vectors[s] for s in known], axis=0, weights=w)


def shift_vectors(
    vectors: dict[str, np.ndarray], reference: list[str], how: str
) -> dict[str, np.ndarray]:
    """``raw`` as is; ``centered`` minus the mean of *reference* molecules;
    ``standardized`` also divided by their spread, dimension by dimension.

    Model vectors are positive, so the mean of a large mixture drifts towards the
    common mean vector and its cosine to anything shrinks with mixture size alone
    (journal E-027). Centering removes that drift; the reference is the training
    molecules only, so nothing about the test leaks into the shift.
    """
    if how == "raw":
        return vectors
    stack = np.stack([vectors[s] for s in reference])
    mean, spread = stack.mean(axis=0), stack.std(axis=0) + 1e-6
    if how == "centered":
        return {s: v - mean for s, v in vectors.items()}
    if how == "standardized":
        return {s: (v - mean) / spread for s, v in vectors.items()}
    raise ValueError(f"unknown shift {how!r}")


def cosine_distances(
    pairs: pd.DataFrame,
    mixtures: dict[str, tuple[str, ...]],
    vectors: dict[str, np.ndarray],
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    used = set(pairs["mixture_1"]) | set(pairs["mixture_2"])
    means = {k: mixture_vector(mixtures[k], vectors, weights) for k in used}
    a = np.stack([means[k] for k in pairs["mixture_1"]])
    b = np.stack([means[k] for k in pairs["mixture_2"]])
    cosine = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return 1.0 - cosine


def fit_scale(raw: np.ndarray, distance: np.ndarray) -> tuple[float, float]:
    """Least-squares line ``distance ~ slope * raw + intercept``."""
    slope, intercept = np.polyfit(raw, distance, deg=1)
    return float(slope), float(intercept)


def cross_validate(
    pairs: pd.DataFrame, predict: Callable[[np.ndarray], np.ndarray]
) -> pd.DataFrame:
    """Leave one study out: *predict* gets a mask of the pairs it may learn from and
    returns predictions for all pairs; only the held-out study's are kept.

    Returns one row per study (``study``, ``pairs``, ``rmse``, ``pearson``) plus a
    ``pooled`` row over all held-out predictions; the predictions themselves are in
    ``.attrs["held_out"]``, in the order of *pairs*, for paired comparisons.
    """
    actual = pairs["distance"].to_numpy()
    predicted = np.empty(len(pairs))
    rows = []
    for study in pairs["dataset"].unique():
        held = (pairs["dataset"] == study).to_numpy()
        predicted[held] = predict(~held)[held]
        rows.append(
            {"study": study, "pairs": int(held.sum()), **score(predicted[held], actual[held])}
        )
    rows.append({"study": "pooled", "pairs": len(pairs), **score(predicted, actual)})
    table = pd.DataFrame(rows)
    table.attrs["held_out"] = predicted
    return table


def rmse_gain_interval(
    candidate: np.ndarray, reference: np.ndarray, actual: np.ndarray, *, resamples: int = 2000
) -> tuple[float, float, float]:
    """RMSE of *candidate* minus RMSE of *reference* with a 95% paired-bootstrap
    interval over pairs. Negative means the candidate is better; it counts as better
    only if the whole interval is below zero."""
    rng = np.random.default_rng(0)
    a, b = (candidate - actual) ** 2, (reference - actual) ** 2
    idx = rng.integers(0, len(actual), size=(resamples, len(actual)))
    diffs = np.sqrt(a[idx].mean(axis=1)) - np.sqrt(b[idx].mean(axis=1))
    low, high = np.percentile(diffs, [2.5, 97.5])
    return float(np.sqrt(a.mean()) - np.sqrt(b.mean())), float(low), float(high)


def leave_one_study_out(pairs: pd.DataFrame, raw: np.ndarray) -> pd.DataFrame:
    """Cross-validate a fixed distance *raw*: only the line is fitted per fold.

    Within one study r does not depend on the line; RMSE does, and that is what this
    measures honestly.
    """
    actual = pairs["distance"].to_numpy()

    def predict(learn: np.ndarray) -> np.ndarray:
        slope, intercept = fit_scale(raw[learn], actual[learn])
        return slope * raw + intercept

    return cross_validate(pairs, predict)


# --- Step 4.3: weighting the molecules of a mixture ---------------------------------
#
# w = exp(theta . z): z are a molecule's standardized properties, theta is fitted to
# the people's distances. theta = 0 is the plain mean of step 4.2, so a fitted theta
# can only help on the pairs it was fitted on; whether it helps elsewhere is what
# cross_validate answers.


def exp_weights(theta: np.ndarray, features: dict[str, np.ndarray]) -> dict[str, float]:
    return {s: float(np.exp(np.clip(z @ theta, -30, 30))) for s, z in features.items()}


def fit_weights(
    pairs: pd.DataFrame,
    mixtures: dict[str, tuple[str, ...]],
    vectors: dict[str, np.ndarray],
    features: dict[str, np.ndarray],
    bound: float = 3.0,
) -> np.ndarray:
    """theta minimizing the squared error of the best line through the weighted
    cosine distances of *pairs*. Bounded: a weight ratio of e^6 between molecules one
    standard deviation apart is already more than the data can support."""
    actual = pairs["distance"].to_numpy()
    n = len(next(iter(features.values())))

    def loss(theta: np.ndarray) -> float:
        raw = cosine_distances(pairs, mixtures, vectors, exp_weights(theta, features))
        slope, intercept = fit_scale(raw, actual)
        return float(np.mean((slope * raw + intercept - actual) ** 2))

    found = minimize(loss, np.zeros(n), method="L-BFGS-B", bounds=[(-bound, bound)] * n)
    return found.x


__all__ = [
    "KEYS",
    "cosine_distances",
    "cross_validate",
    "exp_weights",
    "fit_scale",
    "fit_weights",
    "leaderboard",
    "leave_one_study_out",
    "mixture_vector",
    "rmse_gain_interval",
    "score",
    "shift_vectors",
]
