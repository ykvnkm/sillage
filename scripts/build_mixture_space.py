"""Fit mixture comparison for the service: writes models/<name>/mixtures.json.

    uv run python scripts/build_mixture_space.py

The method is the step 4.2 entry on the DREAM board (journal E-027): standardized
note vectors, plain mean, cosine, a line to the people's scale -- fitted here on the
730 DREAM training pairs only. Molecules are read and embedded through the service's
own code path (``PredictOdor.read`` and ``OdorPredictor.embed``), and the script fails
unless the shipped parameters reproduce the research predictions on the 46 test pairs
exactly: the service and the board must be the same method, not two that look alike.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from sillage.adapters.models.mixture_space import MIXTURES_FILE, StandardizedMeanSpace
from sillage.data.dream import Split, load_dream
from sillage.domain import Refusal
from sillage.interfaces.composition import build_predict_odor
from sillage.paths import DEFAULT_MODEL, project_root
from sillage.research.mixtures import (
    cosine_distances,
    fit_scale,
    leave_one_study_out,
    shift_vectors,
)

RESEARCH_ENTRY = "dream_predictions_mean-embedding.csv"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default=DEFAULT_MODEL)
    args = parser.parse_args()
    directory = project_root() / "models" / args.name
    predict = build_predict_odor(directory, online=False)

    train, test = load_dream(Split.TRAIN), load_dream(Split.TEST)
    smiles = sorted({s for d in (train, test) for mols in d.mixtures.values() for s in mols})
    vectors = {}
    for text in smiles:
        resolved = predict.read(text)
        if isinstance(resolved, Refusal):
            print(f"left out of its mixtures: {text} ({resolved.reason})")
            continue
        vectors[text] = np.asarray(predict.predictor.embed(resolved.molecule))

    reference = sorted({s for mols in train.mixtures.values() for s in mols} & vectors.keys())
    stack = np.stack([vectors[s] for s in reference])
    mean, spread = stack.mean(axis=0), stack.std(axis=0) + 1e-6

    shifted = shift_vectors(vectors, reference, "standardized")
    raw = cosine_distances(train.pairs, train.mixtures, shifted)
    actual = train.pairs["distance"].to_numpy()
    slope, intercept = fit_scale(raw, actual)
    typical_error = float(leave_one_study_out(train.pairs, raw)["rmse"].iloc[-1])

    space = StandardizedMeanSpace(
        mean=mean,
        spread=spread,
        slope=slope,
        intercept=intercept,
        people=actual,
        typical_error=typical_error,
    )
    check(space, vectors, test)

    payload = {
        "model": predict.predictor.name,
        "method": "standardized note vectors, plain mean, cosine; journal E-027",
        "fitted_on": f"DREAM olfactory mixtures, {len(actual)} training pairs",
        "mean": mean.tolist(),
        "spread": spread.tolist(),
        "slope": slope,
        "intercept": intercept,
        "typical_error": typical_error,
        "people": sorted(actual.round(6).tolist()),
    }
    out = directory / MIXTURES_FILE
    out.write_text(json.dumps(payload), encoding="utf-8")
    print(
        f"distance = {slope:.4f} * cosine + {intercept:.4f}; "
        f"cross-validated error {typical_error:.4f} -> {out}"
    )
    return 0


def check(space: StandardizedMeanSpace, vectors: dict, test) -> None:
    """The shipped space must give the research predictions on every test pair."""
    expected = pd.read_csv(project_root() / "results" / RESEARCH_ENTRY)
    got = [
        space.distance(
            [vectors[s] for s in test.mixtures[a] if s in vectors],
            [vectors[s] for s in test.mixtures[b] if s in vectors],
        )
        for a, b in zip(expected["mixture_1"], expected["mixture_2"], strict=True)
    ]
    gap = float(np.max(np.abs(np.asarray(got) - expected["predicted"].to_numpy())))
    if gap > 1e-6:
        raise SystemExit(f"the service would answer differently from the board: max gap {gap:.2e}")
    print(f"service reproduces the board's {len(got)} test predictions (max gap {gap:.1e})")


if __name__ == "__main__":
    raise SystemExit(main())
