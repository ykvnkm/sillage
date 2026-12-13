"""Step 4.4: does learned pooling (attention) beat the plain mean on 730 pairs?

    uv run python scripts/run_mixture_baseline.py    # once: caches the molecule vectors
    uv run python scripts/run_mixture_attention.py   # ~7 min on 10 cores, 258 fits

Writes results/mixture_attention.csv and results/mixture_attention_penalties.csv.

Pooling kinds are described in ``sillage.research.mixture_attention``. The L2
strength is chosen by nested cross-validation: inside each leave-one-study-out
training fold, by a second leave-one-study-out over the remaining studies. The held-out
study never sees the choice. Acceptance gate as in step 4.3 (ADR-0018): the 95%
paired-bootstrap interval of the RMSE difference against the plain mean on held-out
pairs lies wholly below zero. Only then does the entry go on the DREAM board. Journal
E-030.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed

from sillage.data.dream import Split, load_dream
from sillage.paths import project_root
from sillage.research.mixture_attention import Batch, fit
from sillage.research.mixtures import rmse_gain_interval, score, shift_vectors

PENALTIES = (1e-3, 1e-2, 1e-1)
LEARNED = ("pool", "self")
ENTRY = "dream_predictions_attention.csv"
CACHE = "dream_vectors_odor-ensemble-v3.npz"


def held_out(kind: str, penalty: float, batch: Batch, pairs: pd.DataFrame, learn: np.ndarray):
    """Predictions for all *pairs* from a pooling fitted on the *learn* ones."""
    torch.set_num_threads(1)
    part = pairs[learn]
    fitted = fit(
        kind, batch, part.mixture_1, part.mixture_2, part.distance.to_numpy(), penalty=penalty
    )
    return fitted.predict(batch, pairs.mixture_1, pairs.mixture_2)


def main() -> int:
    splits = {split: load_dream(split) for split in Split}
    train = splits[Split.TRAIN]
    with np.load(project_root() / "data" / "interim" / CACHE, allow_pickle=False) as data:
        smiles, notes = list(data["smiles"]), data["notes"]
    reference = sorted({s for mols in train.mixtures.values() for s in mols} & set(smiles))
    vectors = shift_vectors(dict(zip(smiles, notes, strict=True)), reference, "standardized")
    mixtures = {k: v for d in splits.values() for k, v in d.mixtures.items()}
    batch = Batch.build(mixtures, vectors)

    pairs = train.pairs.reset_index(drop=True)
    actual = pairs["distance"].to_numpy()
    studies = list(pairs["dataset"].unique())
    in_study = {s: (pairs["dataset"] == s).to_numpy() for s in studies}

    # Every fit the nested scheme needs, run at once: for outer study o and inner
    # study i (or None for "all of the outer fold"), learn on the rest.
    jobs = []
    for kind in LEARNED:
        for penalty in PENALTIES:
            for outer in [None, *studies]:
                for inner in [None, *studies]:
                    if inner is not None and inner == outer:
                        continue
                    jobs.append((kind, penalty, outer, inner))

    def learn_mask(outer, inner) -> np.ndarray:
        mask = np.ones(len(pairs), dtype=bool)
        for study in (outer, inner):
            if study is not None:
                mask &= ~in_study[study]
        return mask

    print(f"{len(jobs)} fits on {len(pairs)} pairs", flush=True)
    results = Parallel(n_jobs=-1, verbose=1)(
        delayed(held_out)(kind, penalty, batch, pairs, learn_mask(outer, inner))
        for kind, penalty, outer, inner in jobs
    )
    predicted = dict(zip(jobs, results, strict=True))

    def inner_rmse(kind, penalty, outer) -> float:
        """Pooled leave-one-study-out RMSE over the studies of the outer fold."""
        keep = learn_mask(outer, None)
        preds = np.empty(len(pairs))
        for inner in studies:
            if inner != outer:
                preds[in_study[inner]] = predicted[(kind, penalty, outer, inner)][in_study[inner]]
        return float(np.sqrt(np.mean((preds[keep] - actual[keep]) ** 2)))

    # Not used for any choice: what each penalty does on plain leave-one-study-out,
    # to see where learning starts to hurt.
    sweep = []
    for kind in LEARNED:
        for penalty in PENALTIES:
            held = np.empty(len(pairs))
            for study in studies:
                held[in_study[study]] = predicted[(kind, penalty, study, None)][in_study[study]]
            sweep.append({"pooling": kind, "penalty": penalty, **score(held, actual)})
    sweep = pd.DataFrame(sweep).round(4)
    sweep.to_csv(project_root() / "results" / "mixture_attention_penalties.csv", index=False)
    print("\n" + sweep.to_string(index=False))

    rows, chosen = [], {}
    baseline = fit("mean", batch, pairs.mixture_1, pairs.mixture_2, actual, penalty=0.0)
    mean_held = np.empty(len(pairs))
    for study in studies:
        learn = ~in_study[study]
        f = fit("mean", batch, pairs.mixture_1[learn], pairs.mixture_2[learn], actual[learn],
                penalty=0.0)  # fmt: skip
        mean_held[in_study[study]] = f.predict(batch, pairs.mixture_1, pairs.mixture_2)[
            in_study[study]
        ]
    candidates = {"mean": (mean_held, baseline, None)}

    for kind in LEARNED:
        held = np.empty(len(pairs))
        picks = {}
        for study in studies:
            best = min(PENALTIES, key=lambda p, s=study: inner_rmse(kind, p, s))
            picks[study] = best
            held[in_study[study]] = predicted[(kind, best, study, None)][in_study[study]]
        final_penalty = min(PENALTIES, key=lambda p: inner_rmse(kind, p, None))
        torch.set_num_threads(1)
        final = fit(kind, batch, pairs.mixture_1, pairs.mixture_2, actual, penalty=final_penalty)
        candidates[kind] = (held, final, final_penalty)
        chosen[kind] = picks

    for kind, (held, final, penalty) in candidates.items():
        row = {"pooling": kind, "penalty": penalty}
        for study in studies:
            mask = in_study[study]
            row[f"cv_r_{study}"] = score(held[mask], actual[mask])["pearson"]
        cv = score(held, actual)
        row |= {
            "cv_rmse_pooled": cv["rmse"],
            "cv_r_pooled": cv["pearson"],
            "cv_r_mean_over_studies": np.mean([row[f"cv_r_{s}"] for s in studies]),
        }
        gain, low, high = rmse_gain_interval(held, mean_held, actual)
        row |= {"cv_gain_vs_mean": gain, "cv_gain_low": low, "cv_gain_high": high}
        for split in (Split.TEST, Split.VALIDATION):
            d = splits[split]
            out = final.predict(batch, d.pairs.mixture_1, d.pairs.mixture_2)
            result = score(out, d.pairs["distance"].to_numpy())
            row |= {f"{split}_rmse": result["rmse"], f"{split}_r": result["pearson"]}
            if split is Split.TEST:
                row["_test"] = d.pairs[["mixture_1", "mixture_2"]].assign(predicted=out)
        rows.append(row)

    table = pd.DataFrame(rows).sort_values("cv_rmse_pooled", ignore_index=True)
    table.drop(columns=["_test"]).round(4).assign(**table.filter(like="cv_gain").round(6)).to_csv(
        project_root() / "results" / "mixture_attention.csv", index=False
    )
    shown = ["pooling", "penalty", "cv_rmse_pooled", "cv_gain_low", "cv_gain_high", "cv_r_pooled",
             "cv_r_mean_over_studies", "test_rmse", "test_r", "validation_r"]  # fmt: skip
    print("\n" + table[shown].round(4).to_string(index=False))
    print("\npenalty chosen inside each outer fold:", chosen)

    best = table.loc[0]
    entry = project_root() / "results" / ENTRY
    if best["pooling"] != "mean" and best["cv_gain_high"] < 0:
        best["_test"].to_csv(entry, index=False)
        print(f"\nchosen: {best['pooling']} -> {entry}")
    else:
        entry.unlink(missing_ok=True)
        print(
            f"\nbest on cross-validation: {best['pooling']}; no learned pooling beats the "
            "plain mean beyond noise: the board is unchanged"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
