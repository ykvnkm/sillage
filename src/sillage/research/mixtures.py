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


__all__ = ["KEYS", "leaderboard", "score"]
