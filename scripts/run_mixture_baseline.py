"""Step 4.2: a mixture is the mean of its molecules' vectors; distance is a cosine.

    uv run python scripts/run_mixture_baseline.py   # ~1 min the first time, then cached
    uv run python scripts/run_dream_board.py        # puts the chosen variant on the board

Two vectors per molecule from odor-ensemble-v3 are compared:

- ``notes``: the 138 raw note probabilities -- what the service's ``embed()`` returns
  and the odour map is built from;
- ``graph``: the hidden layer of the five graph networks, 5 x 600 numbers -- what the
  POM baseline of the challenge used, from its own network.

Each is used raw, centered and standardized on the training molecules (positive
vectors make the cosine track mixture size, E-027). Of the six variants, the one with
the lowest RMSE on held-out studies, pooled over all 730 training pairs, goes on the
board -- the cross-validated analogue of the challenge's own ranking, never the test
(ADR-0018). Molecules outside the model's scope are left out of their mixture's mean.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sillage.adapters.chem import RdkitMoleculeReader
from sillage.adapters.chem.reader import to_rdkit
from sillage.adapters.models import ArtifactScopePolicy
from sillage.data.dream import Split, load_dream
from sillage.features.graphs import molecular_graph
from sillage.models.artifact import OdorModel
from sillage.paths import model_dir, project_root
from sillage.research.mixtures import (
    cosine_distances,
    fit_scale,
    leave_one_study_out,
    score,
    shift_vectors,
)

KINDS = ("notes", "graph")
SHIFTS = ("raw", "centered", "standardized")
ENTRY = "dream_predictions_mean-embedding.csv"


def vectors(model: OdorModel, smiles: list[str]) -> dict[str, dict[str, np.ndarray]]:
    cache = project_root() / "data" / "interim" / f"dream_vectors_{model.card.name}.npz"
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            kept = list(data["smiles"])
            return {kind: dict(zip(kept, data[kind], strict=True)) for kind in KINDS}

    reader, scope, scorer = RdkitMoleculeReader(), ArtifactScopePolicy(model.scope), model.scorer()
    kept, notes, graph = [], [], []
    for text in smiles:
        molecule = reader.read(text)
        if (refusal := scope.check(molecule)) is not None:
            print(f"  left out of its mixtures: {text} ({refusal.reason.value})")
            continue
        mol = to_rdkit(molecule)
        kept.append(text)
        notes.append(scorer.raw([mol])[0])
        graph.append(model.graph.embed(molecular_graph(mol)))
    np.savez(cache, smiles=np.array(kept), notes=np.array(notes), graph=np.array(graph))
    return {
        "notes": dict(zip(kept, notes, strict=True)),
        "graph": dict(zip(kept, graph, strict=True)),
    }


def main() -> int:
    splits = {split: load_dream(split) for split in Split}
    model = OdorModel.load(model_dir())
    smiles = sorted({s for d in splits.values() for mols in d.mixtures.values() for s in mols})
    by_kind = vectors(model, smiles)
    print(f"{model.card.name}: vectors for {len(by_kind['notes'])} of {len(smiles)} molecules")

    train = splits[Split.TRAIN]
    reference = sorted(
        {s for mols in train.mixtures.values() for s in mols} & by_kind["notes"].keys()
    )
    rows, test_predictions = [], {}
    for kind in KINDS:
        for shift in SHIFTS:
            variant = f"{kind}-{shift}"
            vec = shift_vectors(by_kind[kind], reference, shift)
            raw = {s: cosine_distances(d.pairs, d.mixtures, vec) for s, d in splits.items()}
            cv = leave_one_study_out(train.pairs, raw[Split.TRAIN])
            slope, intercept = fit_scale(raw[Split.TRAIN], train.pairs["distance"].to_numpy())
            row = {
                "variant": variant,
                "cv_rmse_pooled": cv.rmse.iloc[-1],
                "cv_r_pooled": cv.pearson.iloc[-1],
                "cv_r_mean_over_studies": cv.pearson.iloc[:-1].mean(),
                **{
                    f"cv_r_{s}": r
                    for s, r in zip(cv.study.iloc[:-1], cv.pearson.iloc[:-1], strict=True)
                },
            }
            for split in (Split.TEST, Split.VALIDATION):
                pairs = splits[split].pairs
                predicted = slope * raw[split] + intercept
                result = score(predicted, pairs["distance"].to_numpy())
                row |= {f"{split}_rmse": result["rmse"], f"{split}_r": result["pearson"]}
                if split is Split.TEST:
                    test_predictions[variant] = pairs[["mixture_1", "mixture_2"]].assign(
                        predicted=predicted
                    )
            rows.append(row)

    table = pd.DataFrame(rows).sort_values("cv_rmse_pooled", ignore_index=True)
    table.round(4).to_csv(project_root() / "results" / "mixture_baseline.csv", index=False)
    shown = ["variant", "cv_rmse_pooled", "cv_r_pooled", "cv_r_mean_over_studies",
             "test_rmse", "test_r", "validation_rmse", "validation_r"]  # fmt: skip
    print(table[shown].round(4).to_string(index=False))

    chosen = table.loc[0, "variant"]
    entry = project_root() / "results" / ENTRY
    test_predictions[chosen].to_csv(entry, index=False)
    print(f"\nchosen by pooled cross-validated RMSE: {chosen} -> {entry}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
