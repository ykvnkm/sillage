"""DREAM Olfactory Mixtures: pairs of mixtures and how different people find them.

Three splits, three file layouts, one shape after loading: a table of pairs
(``mixture_1``, ``mixture_2``, ``distance`` in [0, 1]) and a mapping from each
mixture key to the SMILES of its molecules. Mixture keys carry the split and the
study, because labels repeat across studies ("1" exists in every one of them).

Facts about the pinned files that the contract below relies on, each checked:

- training mixtures are padded with ``0`` (Ravia 4); CID 0 does not exist, so it
  is dropped, not looked up;
- Bushdid mixture 190 is defined twice, identically; a second, *different*
  definition of one label would be corruption and fails loading;
- validation ratings are raw 0--100 scores of 16 people, each pair rated twice and
  shown in both orders; the distance is their mean divided by 100. Two rated pairs
  (A_1--B_67, A_11--B_70) use mixtures the definitions file lacks and are dropped,
  which leaves the 50 pairs the challenge paper reports.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import pandas as pd

from sillage.data.sources import DREAM_TEAMS, dream_team_source_name, get
from sillage.paths import raw_data_dir

VALIDATION_PAIRS = 50


class DreamContractError(ValueError):
    """The files no longer mean what this loader assumes."""


class Split(StrEnum):
    TRAIN = "train"
    TEST = "test"
    VALIDATION = "validation"


@dataclass(frozen=True, slots=True)
class DreamSplit:
    pairs: pd.DataFrame
    """One row per rated pair: ``dataset``, ``mixture_1``, ``mixture_2``, ``distance``."""

    mixtures: dict[str, tuple[str, ...]]
    """Mixture key -> SMILES of its molecules, in file order, without repeats."""


def _read(source: str, directory: Path) -> pd.DataFrame:
    path = directory / get(source).filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing. Download it first:\n    uv run sillage-data fetch {source}"
        )
    frame = pd.read_csv(path, encoding="utf-8-sig")
    frame.columns = [str(c).strip() for c in frame.columns]
    return frame.map(lambda x: x.strip() if isinstance(x, str) else x)


def _smiles_by_cid(directory: Path) -> dict[int, str]:
    table = _read("dream-molecules", directory)
    return dict(zip(table["CID"].astype(int), table["smiles"], strict=True))


def _mixtures(
    table: pd.DataFrame, key_columns: list[str], prefix: str, smiles: dict[int, str]
) -> dict[str, tuple[str, ...]]:
    cid_columns = [c for c in table.columns if c.startswith("CID")]
    mixtures: dict[str, tuple[str, ...]] = {}
    for _, row in table.iterrows():
        key = "/".join([prefix, *(str(row[c]) for c in key_columns)])
        cids = [int(c) for c in row[cid_columns].dropna() if int(c) != 0]
        missing = [c for c in cids if c not in smiles]
        if missing:
            raise DreamContractError(f"{key}: no SMILES for CIDs {missing}")
        molecules = tuple(dict.fromkeys(smiles[c] for c in cids))
        if not molecules:
            raise DreamContractError(f"{key}: empty mixture")
        if mixtures.get(key, molecules) != molecules:
            raise DreamContractError(f"{key}: defined twice, differently")
        mixtures[key] = molecules
    return mixtures


def _check(pairs: pd.DataFrame, mixtures: dict[str, tuple[str, ...]], split: Split) -> DreamSplit:
    if pairs["distance"].isna().any() or not pairs["distance"].between(0, 1).all():
        raise DreamContractError(f"{split}: distance outside [0, 1] or missing")
    unknown = set(pairs["mixture_1"]).union(pairs["mixture_2"]) - mixtures.keys()
    if unknown:
        raise DreamContractError(
            f"{split}: pairs refer to undefined mixtures {sorted(unknown)[:5]}"
        )
    return DreamSplit(pairs=pairs.reset_index(drop=True), mixtures=mixtures)


def load_dream(split: Split | str, directory: Path | None = None) -> DreamSplit:
    """Load one split with its contract checked.

    Raises:
        FileNotFoundError: a source has not been downloaded.
        DreamContractError: the files violate an assumption listed in the module doc.
    """
    split = Split(split)
    directory = directory if directory is not None else raw_data_dir()
    smiles = _smiles_by_cid(directory)

    if split is Split.TRAIN:
        mixtures = _mixtures(
            _read("dream-train-mixtures", directory), ["Dataset", "Mixture Label"], "train", smiles
        )
        raw = _read("dream-train-distances", directory)
        pairs = pd.DataFrame(
            {
                "dataset": raw["Dataset"],
                "mixture_1": "train/" + raw["Dataset"] + "/" + raw["Mixture 1"].astype(str),
                "mixture_2": "train/" + raw["Dataset"] + "/" + raw["Mixture 2"].astype(str),
                "distance": raw["Experimental Values"],
            }
        )
    elif split is Split.TEST:
        mixtures = _mixtures(
            _read("dream-test-mixtures", directory), ["Mixture Label"], "test", smiles
        )
        raw = _read("dream-test-distances", directory)
        pairs = pd.DataFrame(
            {
                "dataset": raw["Dataset"],
                "mixture_1": "test/" + raw["Mixture 1"].astype(str),
                "mixture_2": "test/" + raw["Mixture 2"].astype(str),
                "distance": raw["Experimental values"],
            }
        )
    else:
        mixtures = _mixtures(
            _read("dream-validation-mixtures", directory), ["Mixture Label"], "validation", smiles
        )
        raw = _read("dream-validation-ratings", directory)
        # Each pair was shown in both orders; order is presentation, not a different pair.
        ordered = raw[["Mixture 1", "Mixture 2"]].apply(sorted, axis=1, result_type="expand")
        raw = raw.assign(**{"Mixture 1": ordered[0], "Mixture 2": ordered[1]})
        grouped = raw.groupby(["Mixture 1", "Mixture 2"], as_index=False)["Distance"].agg(
            ["mean", "size"]
        )
        defined = {key.removeprefix("validation/") for key in mixtures}
        grouped = grouped[grouped["Mixture 1"].isin(defined) & grouped["Mixture 2"].isin(defined)]
        if len(grouped) != VALIDATION_PAIRS:
            raise DreamContractError(
                f"validation: {len(grouped)} defined pairs, expected {VALIDATION_PAIRS}"
            )
        pairs = pd.DataFrame(
            {
                "dataset": "validation",
                "mixture_1": "validation/" + grouped["Mixture 1"],
                "mixture_2": "validation/" + grouped["Mixture 2"],
                "distance": grouped["mean"] / 100,
                "ratings": grouped["size"],
            }
        )
    return _check(pairs, mixtures, split)


def load_test_submissions(directory: Path | None = None) -> pd.DataFrame:
    """Every team's and every organiser baseline's test predictions, long format.

    Columns: ``team``, ``mixture_1``, ``mixture_2`` (test keys), ``predicted``.
    Submissions are matched to the answers by mixture labels, never by row order:
    the files do not share one.
    """
    directory = directory if directory is not None else raw_data_dir()
    frames = []
    for team in DREAM_TEAMS:
        raw = _read(dream_team_source_name(team), directory)
        frames.append(
            pd.DataFrame(
                {
                    "team": team,
                    "mixture_1": "test/" + raw["Mixture_1"].astype(str),
                    "mixture_2": "test/" + raw["Mixture_2"].astype(str),
                    "predicted": raw["Predicted_Experimental_Values"],
                }
            )
        )
    # The baselines file has no mixture labels and is not in the answers' order (only
    # 36 distinct values among 46 answers, so matching by value is ambiguous). Its rows
    # follow the top-6 file, which has labels; both answer columns must agree with the
    # answers file under that labelling, or the pairing is wrong.
    labels = _read("dream-test-top6", directory)
    keys = pd.DataFrame(
        {
            "mixture_1": "test/" + labels["Mixture 1"].astype(str),
            "mixture_2": "test/" + labels["Mixture 2"].astype(str),
        }
    )
    baselines = _read("dream-test-baselines", directory)
    answers = keys.merge(
        load_dream(Split.TEST, directory).pairs, how="left", on=["mixture_1", "mixture_2"]
    )
    for copy in (labels["Experimental_Values"], baselines["Experimental_Values"]):
        if len(copy) != len(answers) or not (copy.round(6) == answers["distance"].round(6)).all():
            raise DreamContractError("baselines file does not line up with the test answers")
    for column in baselines.columns:
        if column.startswith("Predicted_Values_"):
            frames.append(
                pd.DataFrame(
                    {
                        "team": "baseline: " + column.removeprefix("Predicted_Values_"),
                        "mixture_1": answers["mixture_1"],
                        "mixture_2": answers["mixture_2"],
                        "predicted": baselines[column],
                    }
                )
            )
    return pd.concat(frames, ignore_index=True)


__all__ = [
    "DreamContractError",
    "DreamSplit",
    "Split",
    "load_dream",
    "load_test_submissions",
]
