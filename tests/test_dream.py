"""DREAM mixtures: the loader's contract and the official scoring, on tiny files.

The files mimic the pinned layouts, quirks included: zero padding, a mixture defined
twice, validation pairs shown in both orders, a BOM in a header, labelless baselines.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from sillage.data import dream
from sillage.data.sources import DREAM_TEAMS, dream_team_source_name, get
from sillage.research.mixtures import leaderboard, score

SMILES = {1: "CCO", 2: "CCCO", 3: "c1ccccc1", 4: "CC=O"}


def _write(directory: Path, source: str, text: str) -> None:
    (directory / get(source).filename).write_text(text, encoding="utf-8")


@pytest.fixture
def raw(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(dream, "VALIDATION_PAIRS", 2)
    _write(
        tmp_path,
        "dream-molecules",
        "CID,smiles\n" + "".join(f"{k},{v}\n" for k, v in SMILES.items()),
    )
    _write(
        tmp_path,
        "dream-train-mixtures",
        "Dataset,Mixture Label,CID,CID,CID\n"
        "Snitz 1,1,1,2,\n"
        "Snitz 1,2,3,0,0\n"  # zero padding
        "Bushdid,1,4,1,\n"
        "Bushdid,1,4,1,\n",  # defined twice, identically
    )
    _write(
        tmp_path,
        "dream-train-distances",
        "Dataset,Mixture 1,Mixture 2,Experimental Values\nSnitz 1,1,2,0.6\nBushdid,1,1,0.2\n",
    )
    _write(tmp_path, "dream-test-mixtures", "Mixture Label,CID,CID\n1,1,2\n2,3,4\n3,1,4\n")
    _write(
        tmp_path,
        "dream-test-distances",
        "Dataset,Mixture 1,Mixture 2,Experimental values\nt1,1,2,0.7\nt2,1,3,0.5\n",
    )
    _write(
        tmp_path,
        "dream-validation-mixtures",
        ",Mixture Label,CID,CID.1\n0,A_1,1,2\n1,B_1,3,\n2,B_2,4,1.0\n",
    )
    _write(
        tmp_path,
        "dream-validation-ratings",
        "﻿Subject Code,Mixture 1,Mixture 2,Rep,Distance\n"
        "P1,A_1, B_1,1,40\nP1,B_1,A_1,2,60\n"  # both orders: one pair
        "P1,A_1,B_2,1,10\n"
        "P1,A_1,B_9,1,90\n",  # B_9 is not defined: dropped
    )
    for team in DREAM_TEAMS:
        _write(
            tmp_path,
            dream_team_source_name(team),
            "Dataset,Mixture_1,Mixture_2,Predicted_Experimental_Values\nt2,1,3,0.5\nt1,1,2,0.7\n",
        )
    # Labels and baselines are in the reverse of the answers' order.
    _write(
        tmp_path,
        "dream-test-top6",
        "Dataset,Type,Mixture 1,Mixture 2,Experimental_Values\nt2,x,1,3,0.5\nt1,x,1,2,0.7\n",
    )
    _write(
        tmp_path,
        "dream-test-baselines",
        "Type,Experimental_Values,Predicted_Values_POM\nx,0.5,0.4\nx,0.7,0.9\n",
    )
    return tmp_path


def test_training_mixtures_drop_padding_and_accept_an_identical_repeat(raw: Path) -> None:
    split = dream.load_dream("train", raw)
    assert split.mixtures["train/Snitz 1/2"] == ("c1ccccc1",)
    assert split.mixtures["train/Bushdid/1"] == ("CC=O", "CCO")
    assert split.pairs["mixture_1"].tolist() == ["train/Snitz 1/1", "train/Bushdid/1"]


def test_a_mixture_defined_twice_differently_fails(raw: Path) -> None:
    path = raw / get("dream-train-mixtures").filename
    path.write_text(path.read_text() + "Bushdid,1,2,3,\n")
    with pytest.raises(dream.DreamContractError, match="defined twice"):
        dream.load_dream("train", raw)


def test_a_molecule_without_smiles_fails(raw: Path) -> None:
    path = raw / get("dream-test-mixtures").filename
    path.write_text(path.read_text() + "4,99,1\n")
    with pytest.raises(dream.DreamContractError, match="no SMILES"):
        dream.load_dream("test", raw)


def test_a_distance_outside_the_unit_interval_fails(raw: Path) -> None:
    _write(
        raw, "dream-test-distances", "Dataset,Mixture 1,Mixture 2,Experimental values\nt1,1,2,1.5\n"
    )
    with pytest.raises(dream.DreamContractError, match=r"\[0, 1\]"):
        dream.load_dream("test", raw)


def test_validation_merges_both_orders_and_drops_undefined_mixtures(raw: Path) -> None:
    pairs = dream.load_dream("validation", raw).pairs.set_index(["mixture_1", "mixture_2"])
    assert len(pairs) == 2
    assert pairs.loc[("validation/A_1", "validation/B_1"), "distance"] == pytest.approx(0.5)
    assert pairs.loc[("validation/A_1", "validation/B_1"), "ratings"] == 2


def test_submissions_are_keyed_by_mixture_labels_baselines_included(raw: Path) -> None:
    submissions = dream.load_test_submissions(raw)
    assert submissions["team"].nunique() == len(DREAM_TEAMS) + 1
    pom = submissions[submissions["team"] == "baseline: POM"].set_index(["mixture_1", "mixture_2"])
    assert pom.loc[("test/1", "test/2"), "predicted"] == pytest.approx(0.9)


def test_baselines_that_do_not_line_up_with_the_answers_fail(raw: Path) -> None:
    _write(
        raw,
        "dream-test-baselines",
        "Type,Experimental_Values,Predicted_Values_POM\nx,0.7,0.4\nx,0.5,0.9\n",
    )
    with pytest.raises(dream.DreamContractError, match="line up"):
        dream.load_test_submissions(raw)


def test_score_matches_the_definition() -> None:
    result = score(np.array([0.5, 0.7, 0.9]), np.array([0.4, 0.7, 1.0]))
    assert result["rmse"] == pytest.approx(np.sqrt(0.02 / 3))
    assert result["pearson"] == pytest.approx(np.corrcoef([0.5, 0.7, 0.9], [0.4, 0.7, 1.0])[0, 1])
    assert np.isnan(score(np.full(3, 0.5), np.array([0.4, 0.7, 1.0]))["pearson"])


def test_leaderboard_matches_by_labels_and_ranks_by_rmse() -> None:
    answers = pd.DataFrame(
        {"mixture_1": ["a", "b"], "mixture_2": ["c", "d"], "distance": [0.2, 0.8]}
    )
    submissions = pd.DataFrame(
        {
            "team": ["good", "good", "bad", "bad"],
            "mixture_1": ["b", "a", "a", "b"],  # "good" is in reverse order
            "mixture_2": ["d", "c", "c", "d"],
            "predicted": [0.8, 0.2, 0.8, 0.2],
        }
    )
    board = leaderboard(submissions, answers)
    assert board["team"].tolist() == ["good", "bad"]
    assert board.loc[0, "rmse"] == pytest.approx(0.0)


def test_leaderboard_refuses_an_entry_that_misses_a_pair() -> None:
    answers = pd.DataFrame(
        {"mixture_1": ["a", "b"], "mixture_2": ["c", "d"], "distance": [0.2, 0.8]}
    )
    partial = pd.DataFrame(
        {"team": ["x"], "mixture_1": ["a"], "mixture_2": ["c"], "predicted": [0.2]}
    )
    with pytest.raises(ValueError, match="every pair"):
        leaderboard(partial, answers)
