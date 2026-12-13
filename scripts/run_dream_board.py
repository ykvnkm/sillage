"""Recompute the DREAM mixtures leaderboard from the teams' own test submissions.

    uv run sillage-data fetch            # once
    uv run python scripts/run_dream_board.py   # results/dream_leaderboard.csv

This is the bar for Phase 4: every model of ours is added to this table, scored by
the same function on the same 46 pairs. The floor row predicts the mean training
distance for every pair -- what knowing nothing about molecules is worth. Journal E-026.

Our entries are the files ``results/dream_predictions_<name>.csv`` (columns
``mixture_1``, ``mixture_2``, ``predicted``) that the step scripts write, for example
scripts/run_mixture_baseline.py; each appears as ``sillage: <name>``.
"""

from __future__ import annotations

import pandas as pd

from sillage.data.dream import Split, load_dream, load_test_submissions
from sillage.paths import project_root
from sillage.research.mixtures import leaderboard

FLOOR = "floor: mean training distance"


def main() -> int:
    answers = load_dream(Split.TEST).pairs
    submissions = load_test_submissions()
    floor = answers[["mixture_1", "mixture_2"]].assign(
        team=FLOOR, predicted=load_dream(Split.TRAIN).pairs["distance"].mean()
    )
    ours = [
        pd.read_csv(path).assign(team="sillage: " + path.stem.removeprefix("dream_predictions_"))
        for path in sorted((project_root() / "results").glob("dream_predictions_*.csv"))
    ]
    board = leaderboard(pd.concat([submissions, floor, *ours], ignore_index=True), answers)

    out = project_root() / "results" / "dream_leaderboard.csv"
    board.round(4).to_csv(out, index=False)
    print(board.round(4).to_string(index=False))
    spread = answers["distance"].std()
    print(f"\n{len(answers)} test pairs, answers' spread (std) {spread:.4f} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
