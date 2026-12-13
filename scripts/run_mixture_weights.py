"""Step 4.3: should some molecules count more than others in a mixture?

    uv run python scripts/run_mixture_baseline.py   # once: caches the molecule vectors
    uv run python scripts/run_mixture_weights.py    # ~4 min -> results/mixture_weights.csv

Starts from the step 4.2 entry (standardized note vectors, plain mean) and weighs each
molecule by w = exp(theta . z), z its standardized properties:

- ``mw``, ``tpsa``, ``logp``: stand-ins for volatility (RDKit has no vapour pressure);
  heavy, polar molecules evaporate less;
- ``odorless``: the model's own probability that the molecule has no smell;
- ``mass``: the sum of all 138 note probabilities, how much smell the model sees.

Plus one weighting with nothing fitted: 1 - P(odorless). theta is fitted inside each
fold of the leave-one-study-out cross-validation, never on the held-out study, and the
variant is chosen by pooled cross-validated RMSE as in step 4.2 (ADR-0018), and goes on
the board only if it beats the plain mean beyond noise: the 95% paired-bootstrap
interval of the RMSE difference on held-out pairs lies wholly below zero. Journal E-028.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

from sillage.data.dream import Split, load_dream
from sillage.models.artifact import OdorModel
from sillage.paths import model_dir, project_root
from sillage.research.mixtures import (
    cosine_distances,
    cross_validate,
    exp_weights,
    fit_scale,
    fit_weights,
    rmse_gain_interval,
    score,
    shift_vectors,
)

PROPERTIES = ("mw", "tpsa", "logp", "odorless", "mass")
FITTED = {name: (name,) for name in PROPERTIES} | {"all": PROPERTIES}
ENTRY = "dream_predictions_weighted.csv"


def main() -> int:
    splits = {split: load_dream(split) for split in Split}
    train = splits[Split.TRAIN]
    model = OdorModel.load(model_dir())
    cache = project_root() / "data" / "interim" / f"dream_vectors_{model.card.name}.npz"
    with np.load(cache, allow_pickle=False) as data:
        smiles, notes = list(data["smiles"]), data["notes"]

    reference = sorted({s for mols in train.mixtures.values() for s in mols} & set(smiles))
    vectors = shift_vectors(dict(zip(smiles, notes, strict=True)), reference, "standardized")

    mols = [Chem.MolFromSmiles(s) for s in smiles]
    table = pd.DataFrame(
        {
            "mw": [Descriptors.MolWt(m) for m in mols],
            "tpsa": [rdMolDescriptors.CalcTPSA(m) for m in mols],
            "logp": [Crippen.MolLogP(m) for m in mols],
            "odorless": notes[:, model.label_names.index("odorless")],
            "mass": notes.sum(axis=1),
        },
        index=smiles,
    )
    z = (table - table.loc[reference].mean()) / table.loc[reference].std()

    def evaluate(name: str, weights_for) -> dict:
        """*weights_for(learn_pairs)* returns molecule weights learned from those pairs."""
        actual = train.pairs["distance"].to_numpy()

        def predict(learn: np.ndarray) -> np.ndarray:
            weights = weights_for(train.pairs[learn])
            raw = cosine_distances(train.pairs, train.mixtures, vectors, weights)
            slope, intercept = fit_scale(raw[learn], actual[learn])
            return slope * raw + intercept

        cv = cross_validate(train.pairs, predict)
        weights = weights_for(train.pairs)
        raw_train = cosine_distances(train.pairs, train.mixtures, vectors, weights)
        slope, intercept = fit_scale(raw_train, actual)
        row = {
            "weighting": name,
            "_held_out": cv.attrs["held_out"],
            "cv_rmse_pooled": cv.rmse.iloc[-1],
            "cv_r_pooled": cv.pearson.iloc[-1],
            "cv_r_mean_over_studies": cv.pearson.iloc[:-1].mean(),
            **{
                f"cv_r_{s}": r
                for s, r in zip(cv.study.iloc[:-1], cv.pearson.iloc[:-1], strict=True)
            },
        }
        for split in (Split.TEST, Split.VALIDATION):
            d = splits[split]
            predicted = slope * cosine_distances(d.pairs, d.mixtures, vectors, weights) + intercept
            result = score(predicted, d.pairs["distance"].to_numpy())
            row |= {f"{split}_rmse": result["rmse"], f"{split}_r": result["pearson"]}
            if split is Split.TEST:
                row["_test"] = d.pairs[["mixture_1", "mixture_2"]].assign(predicted=predicted)
        rmse, r = row["cv_rmse_pooled"], row["cv_r_mean_over_studies"]
        print(f"  {name}: cv rmse {rmse:.4f}, cv r {r:.3f}")
        return row

    rows = [
        evaluate("uniform", lambda _: None),
        evaluate(
            "1 - P(odorless)", lambda _: dict(zip(smiles, 1.0 - table["odorless"], strict=True))
        ),
    ]
    thetas = {}
    for name, columns in FITTED.items():
        features = {s: z.loc[s, list(columns)].to_numpy(float) for s in smiles}

        def weights_for(pairs: pd.DataFrame, features=features, name=name) -> dict[str, float]:
            theta = fit_weights(pairs, train.mixtures, vectors, features)
            thetas[name] = dict(zip(FITTED[name], theta.round(3), strict=True))
            return exp_weights(theta, features)

        rows.append(evaluate(f"fitted: {name}", weights_for))

    result = pd.DataFrame(rows).sort_values("cv_rmse_pooled", ignore_index=True)
    actual = train.pairs["distance"].to_numpy()
    uniform = rows[0]["_held_out"]
    gains = [rmse_gain_interval(h, uniform, actual) for h in result["_held_out"]]
    result["cv_gain_vs_uniform"] = [g[0] for g in gains]
    result["cv_gain_low"] = [g[1] for g in gains]
    result["cv_gain_high"] = [g[2] for g in gains]
    result.drop(columns=["_test", "_held_out"]).round(4).assign(
        **result.filter(like="cv_gain").round(6)
    ).to_csv(project_root() / "results" / "mixture_weights.csv", index=False)
    shown = ["weighting", "cv_rmse_pooled", "cv_gain_low", "cv_gain_high", "cv_r_pooled",
             "cv_r_mean_over_studies", "test_rmse", "test_r", "validation_r"]  # fmt: skip
    print("\n" + result[shown].round(4).to_string(index=False))
    print("\ntheta fitted on all training pairs:", thetas)

    best = result.loc[0]
    entry = project_root() / "results" / ENTRY
    if best["weighting"] != "uniform" and best["cv_gain_high"] < 0:
        best["_test"].to_csv(entry, index=False)
        print(f"\nchosen: {best['weighting']} -> {entry}")
    else:
        entry.unlink(missing_ok=True)
        gain, low, high = best[["cv_gain_vs_uniform", "cv_gain_low", "cv_gain_high"]]
        print(
            f"\nbest on cross-validation: {best['weighting']}, gain {gain:+.4f} "
            f"[{low:+.4f}, {high:+.4f}] includes zero: "
            "no weighting beats the plain mean beyond noise; the board is unchanged"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
