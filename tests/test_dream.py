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
from sillage.research.mixtures import (
    cosine_distances,
    cross_validate,
    exp_weights,
    fit_scale,
    fit_weights,
    leaderboard,
    leave_one_study_out,
    mixture_vector,
    rmse_gain_interval,
    score,
    shift_vectors,
)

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


# --- step 4.2: the embedding-average baseline -------------------------------------

VECTORS = {"a": np.array([1.0, 0.0]), "b": np.array([0.0, 1.0]), "c": np.array([1.0, 1.0])}


def test_mixture_vector_leaves_out_molecules_without_a_vector() -> None:
    assert mixture_vector(("a", "b", "unknown"), VECTORS) == pytest.approx([0.5, 0.5])
    with pytest.raises(ValueError, match="no molecule"):
        mixture_vector(("unknown",), VECTORS)


def test_cosine_distance_is_zero_for_the_same_direction_and_one_for_orthogonal() -> None:
    mixtures = {"m1": ("a",), "m2": ("a", "a"), "m3": ("b",)}
    pairs = pd.DataFrame({"mixture_1": ["m1", "m1"], "mixture_2": ["m2", "m3"]})
    assert cosine_distances(pairs, mixtures, VECTORS) == pytest.approx([0.0, 1.0])


def test_shift_vectors_centers_and_scales_on_the_reference_only() -> None:
    centered = shift_vectors(VECTORS, ["a", "b"], "centered")
    assert np.mean([centered["a"], centered["b"]], axis=0) == pytest.approx([0.0, 0.0])
    assert centered["c"] == pytest.approx([0.5, 0.5])
    standardized = shift_vectors(VECTORS, ["a", "b"], "standardized")
    assert np.std([standardized["a"], standardized["b"]], axis=0) == pytest.approx(
        [1.0, 1.0], rel=1e-4
    )
    assert shift_vectors(VECTORS, ["a"], "raw") is VECTORS
    with pytest.raises(ValueError, match="unknown shift"):
        shift_vectors(VECTORS, ["a"], "whitened")


def test_leave_one_study_out_never_fits_the_line_on_the_held_out_study() -> None:
    # Study "x" follows distance = raw, study "y" distance = raw + 0.5. Fitted on
    # "y" alone, the line predicts "x" with an error of exactly 0.5.
    raw = np.array([0.1, 0.2, 0.3, 0.1, 0.2, 0.3])
    pairs = pd.DataFrame(
        {"dataset": ["x"] * 3 + ["y"] * 3, "distance": np.r_[raw[:3], raw[3:] + 0.5]}
    )
    result = leave_one_study_out(pairs, raw).set_index("study")
    assert result.loc["x", "rmse"] == pytest.approx(0.5)
    assert result.loc["x", "pearson"] == pytest.approx(1.0)
    assert result.loc["pooled", "pairs"] == 6
    assert fit_scale(raw[:3], raw[:3]) == pytest.approx((1.0, 0.0))


# --- step 4.3: weighting the molecules of a mixture ---------------------------------


def test_weighted_mixture_vector_follows_the_weights() -> None:
    weights = {"a": 3.0, "b": 1.0}
    assert mixture_vector(("a", "b"), VECTORS, weights) == pytest.approx([0.75, 0.25])


def test_cross_validate_hands_out_held_out_predictions_in_pair_order() -> None:
    pairs = pd.DataFrame({"dataset": ["x", "y", "x"], "distance": [0.1, 0.5, 0.3]})
    seen = []

    def predict(learn: np.ndarray) -> np.ndarray:
        seen.append(learn.copy())
        return np.where(learn, -1.0, pairs["distance"].to_numpy())  # perfect when held out

    table = cross_validate(pairs, predict)
    assert table.attrs["held_out"] == pytest.approx([0.1, 0.5, 0.3])
    assert [m.tolist() for m in seen] == [[False, True, False], [True, False, True]]


def test_rmse_gain_interval_separates_a_real_gain_from_none() -> None:
    rng = np.random.default_rng(1)
    actual = rng.random(300)
    noisy = actual + rng.normal(0, 0.1, 300)
    better = actual + rng.normal(0, 0.05, 300)
    gain, low, high = rmse_gain_interval(better, noisy, actual)
    assert gain < 0 and high < 0
    _, low, high = rmse_gain_interval(noisy, noisy, actual)
    assert low == high == 0


def test_fit_weights_recovers_the_weighting_that_generated_the_distances() -> None:
    rng = np.random.default_rng(2)
    molecules = [f"m{i}" for i in range(8)]
    vectors = {m: rng.normal(size=4) for m in molecules}
    features = {m: np.array([z]) for m, z in zip(molecules, rng.normal(size=8), strict=True)}
    mixtures = {f"x{i}": tuple(rng.choice(molecules, size=3, replace=False)) for i in range(14)}
    keys = list(mixtures)
    pairs = pd.DataFrame(
        [(keys[i], keys[j]) for i in range(14) for j in range(i + 1, 14)][:60],
        columns=["mixture_1", "mixture_2"],
    )
    truth = exp_weights(np.array([1.0]), features)
    pairs["distance"] = 0.5 * cosine_distances(pairs, mixtures, vectors, truth) + 0.2
    theta = fit_weights(pairs, mixtures, vectors, features)
    assert theta == pytest.approx([1.0], abs=0.05)
