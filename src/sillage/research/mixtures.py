"""Scoring mixture-distance predictions the way the DREAM challenge scored them.

The 2024 scoring script (Sage-Bionetworks-Challenges/olfactory-mixtures-prediction,
evaluation/score.py at 2251fa4) computes two numbers over all test pairs: RMSE and
Pearson's r, and ranks teams by RMSE. Reproduced here rather than imported, with one
deliberate difference: predictions are matched to answers by mixture labels, never
by row order.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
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


def mixture_vector(molecules: tuple[str, ...], vectors: dict[str, np.ndarray]) -> np.ndarray:
    """Mean vector of the molecules the model has a vector for.

    Molecules without one (outside the model's scope) are left out rather than
    guessed; a mixture with none left is an error, not a zero vector.
    """
    known = [vectors[s] for s in molecules if s in vectors]
    if not known:
        raise ValueError(f"no molecule of the mixture has a vector: {molecules}")
    return np.mean(known, axis=0)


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
    pairs: pd.DataFrame, mixtures: dict[str, tuple[str, ...]], vectors: dict[str, np.ndarray]
) -> np.ndarray:
    means = {key: mixture_vector(mols, vectors) for key, mols in mixtures.items()}
    a = np.stack([means[k] for k in pairs["mixture_1"]])
    b = np.stack([means[k] for k in pairs["mixture_2"]])
    cosine = (a * b).sum(axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    return 1.0 - cosine


def fit_scale(raw: np.ndarray, distance: np.ndarray) -> tuple[float, float]:
    """Least-squares line ``distance ~ slope * raw + intercept``."""
    slope, intercept = np.polyfit(raw, distance, deg=1)
    return float(slope), float(intercept)


def leave_one_study_out(pairs: pd.DataFrame, raw: np.ndarray) -> pd.DataFrame:
    """Predict each training study from a line fitted on the other studies.

    Returns one row per study (``study``, ``pairs``, ``rmse``, ``pearson``) plus a
    ``pooled`` row over all held-out predictions. Within one study r does not depend
    on the line; RMSE does, and that is what this measures honestly.
    """
    predicted = np.empty(len(pairs))
    rows = []
    for study in pairs["dataset"].unique():
        held = (pairs["dataset"] == study).to_numpy()
        slope, intercept = fit_scale(raw[~held], pairs["distance"].to_numpy()[~held])
        predicted[held] = slope * raw[held] + intercept
        scores = score(predicted[held], pairs["distance"].to_numpy()[held])
        rows.append({"study": study, "pairs": int(held.sum()), **scores})
    pooled = score(predicted, pairs["distance"].to_numpy())
    rows.append({"study": "pooled", "pairs": len(pairs), **pooled})
    return pd.DataFrame(rows)


__all__ = [
    "KEYS",
    "cosine_distances",
    "fit_scale",
    "leaderboard",
    "leave_one_study_out",
    "mixture_vector",
    "score",
    "shift_vectors",
]
