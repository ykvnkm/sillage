"""Comparing two mixtures: the shipped arithmetic, and the HTTP contract around it.

The research method itself is tested in ``test_dream.py``; here, that the service
applies it the same way, and that every line a person typed is accounted for.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from sillage.adapters.models import StandardizedMeanSpace
from sillage.application.compare_mixtures import MAX_COMPONENTS
from sillage.interfaces.api.app import create_app
from sillage.interfaces.composition import build_services

# --- the space ---------------------------------------------------------------------


def space(**overrides) -> StandardizedMeanSpace:
    params = {
        "mean": [1.0, 1.0],
        "spread": [2.0, 2.0],
        "slope": 0.5,
        "intercept": 0.25,
        "people": [0.1, 0.4, 0.4, 0.9],
        "typical_error": 0.1,
    }
    return StandardizedMeanSpace(**(params | overrides))


def test_distance_is_the_fitted_line_over_cosine_of_standardized_means() -> None:
    # Standardized: (3,1)->(1,0) and (1,3)->(0,1); orthogonal, cosine distance 1.
    assert space().distance([(3.0, 1.0)], [(1.0, 3.0)]) == pytest.approx(0.75)
    # The mean is taken after standardizing: (3,1) and (1,3) average to (0.5, 0.5).
    assert space().distance([(3.0, 1.0), (1.0, 3.0)], [(5.0, 5.0)]) == pytest.approx(0.25)


def test_distance_stays_on_the_people_scale() -> None:
    assert space(slope=2.0).distance([(3.0, 1.0)], [(-1.0, 1.0)]) == 1.0


def test_share_counts_rated_pairs_strictly_more_distant() -> None:
    assert space().more_distant_share(0.4) == 0.25
    assert space().more_distant_share(0.0) == 1.0
    assert space().more_distant_share(1.0) == 0.0


def test_a_space_out_of_step_with_the_model_fails_loudly() -> None:
    with pytest.raises(ValueError, match="out of step"):
        space().distance([(1.0, 2.0, 3.0)], [(1.0, 2.0)])


def test_the_file_round_trips(tmp_path: Path) -> None:
    path = tmp_path / "mixtures.json"
    path.write_text(
        json.dumps(
            {
                "mean": [1, 1],
                "spread": [2, 2],
                "slope": 0.5,
                "intercept": 0.25,
                "people": [0.5],
                "typical_error": 0.1,
                "model": "ignored",
            }
        )
    )
    loaded = StandardizedMeanSpace.from_file(path)
    assert loaded.distance([(3.0, 1.0)], [(1.0, 3.0)]) == pytest.approx(0.75)
    assert loaded.typical_error == 0.1


# --- the endpoint ------------------------------------------------------------------


@pytest.fixture
def client(artifact: Path) -> Iterator[TestClient]:
    with TestClient(create_app(lambda: build_services(artifact))) as test_client:
        yield test_client


def test_compare_answers_with_the_documented_shape(client: TestClient) -> None:
    response = client.post("/compare", json={"first": ["CCCCO", "CCO"], "second": ["c1ccccc1O"]})

    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "mini"
    assert 0.0 <= body["distance"] <= 1.0
    # Three rated pairs in the fixture: the share can only be a third of something.
    assert round(body["more_distant_share"] * 3, 3) in {0.0, 1.0, 2.0, 3.0}
    assert body["typical_error"] == 0.1
    assert body["identical"] is False
    assert [c["query"] for c in body["first"]] == ["CCCCO", "CCO"]
    assert all(c["counted"] for c in body["first"] + body["second"])


def test_refused_and_repeated_lines_are_shown_and_left_out(client: TestClient) -> None:
    both = client.post("/compare", json={"first": ["CCCCO"], "second": ["CCO"]}).json()
    with_extras = client.post(
        "/compare", json={"first": ["CCCCO", "BrCCCC", "OCCCC", "  "], "second": ["CCO"]}
    ).json()

    rows = [(c["query"], c["counted"], c["repeated"]) for c in with_extras["first"]]
    assert rows == [("CCCCO", True, False), ("BrCCCC", False, False), ("OCCCC", False, True)]
    assert with_extras["first"][1]["refusal"]["reason"] == "unseen_element"
    # Left out means left out: the answer is the one without the extra lines.
    assert with_extras["distance"] == both["distance"]


def test_the_same_molecules_on_both_sides_are_flagged_identical(client: TestClient) -> None:
    body = client.post(
        "/compare", json={"first": ["CCCCO", "CCO"], "second": ["OCC", "OCCCC"]}
    ).json()
    assert body["identical"] is True


@pytest.mark.parametrize(
    ("payload", "reason"),
    [
        ({"first": ["BrCCCC"], "second": ["CCO"]}, "no_usable_molecule"),
        ({"first": ["CCO"], "second": ["   "]}, "invalid_input"),
        ({"first": [], "second": ["CCO"]}, "invalid_input"),
        ({"first": ["CCO"] * (MAX_COMPONENTS + 1), "second": ["CCO"]}, "invalid_input"),
        ({"first": ["CCO"]}, "invalid_input"),
    ],
)
def test_compare_refusals_share_the_422_shape(
    client: TestClient, payload: dict, reason: str
) -> None:
    response = client.post("/compare", json=payload)

    assert response.status_code == 422
    assert response.json()["refused"] is True
    assert response.json()["reason"] == reason


def test_a_model_without_mixture_parameters_says_so(artifact: Path) -> None:
    app = create_app(lambda: dataclasses.replace(build_services(artifact), compare=None))
    with TestClient(app) as client:
        assert (
            client.post("/compare", json={"first": ["CCO"], "second": ["CCO"]}).status_code == 404
        )
