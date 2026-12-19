"""Declarative registry of external data sources.

Each source is described once and that description serves three purposes:
downloading it, verifying it did not change, and generating the "Data provenance"
section of the README. The raw bytes themselves never enter the repository --
only these descriptions and the checksums that identify them.

Adding a source means adding an entry here, not writing another script.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from urllib.parse import quote


class Redistribution(StrEnum):
    """What this project is allowed to republish, as opposed to merely download."""

    ALLOWED = "allowed"
    """Permissive licence: the data itself may be redistributed with attribution."""

    DERIVED_ONLY = "derived-only"
    """Only derived artefacts may be published: weights, embeddings, aggregates."""

    FORBIDDEN = "forbidden"
    """Neither the data nor close derivatives may be republished."""


@dataclass(frozen=True, slots=True)
class DataSource:
    """One downloadable artefact, pinned to an exact revision and checksum."""

    name: str
    """Stable identifier. Used as the CLI argument; never rename it casually."""

    url: str
    """Direct link. Must address an immutable revision (a commit, not a branch)."""

    filename: str
    """Name the file is stored under in data/raw/."""

    sha256: str | None
    """Expected digest, or None until the first download pins it (trust on first use)."""

    licence: str
    homepage: str
    redistribution: Redistribution
    description: str

    @property
    def is_pinned(self) -> bool:
        """False while the checksum is still unknown, i.e. integrity is unverified."""
        return self.sha256 is not None


# The curated Goodscents + Leffingwell merge shipped inside OpenPOM: 4983 molecules
# labelled with 138 odour descriptors. Primary training set for L0.
# Pinned to the commit that last touched the file (2023-08-20), not to a branch:
# a branch URL silently changes contents and turns integrity checks into noise.
_OPENPOM_COMMIT = "8c345c1451bc3660c1e38575814d793beff2ed9f"

OPENPOM_CURATED = DataSource(
    name="openpom-curated-gs-lf",
    url=(
        f"https://raw.githubusercontent.com/BioMachineLearning/openpom/{_OPENPOM_COMMIT}"
        "/openpom/data/curated_datasets/curated_GS_LF_merged_4983.csv"
    ),
    filename="curated_GS_LF_merged_4983.csv",
    sha256="0c18b6e9f0f99b772203ba4da30a96b3d60db700349376cbafe23512a9baa704",
    licence="MIT",
    homepage="https://github.com/BioMachineLearning/openpom",
    redistribution=Redistribution.ALLOWED,
    description="Curated Goodscents/Leffingwell merge: 4983 molecules, multilabel odours.",
)


# The two expert collections OpenPOM merged, before the merge: same molecules, labels
# kept apart. Used to measure how far the experts agree with each other -- the
# ceiling any model of their labels can reach (journal E-018) -- and later to recover
# the stereochemistry the merge dropped (E-015).
#
# Pyrfume ships no licence file for either. Goodscents is a scrape of a commercial
# website, Leffingwell's terms sit in a PDF under "use restrictions". Treated the way
# CONCEPT treats scraped data: download and measure locally, publish only derived
# aggregates, never the records.
_PYRFUME_COMMIT = "8054ea98ed675005ec10e67359902f500e4911b0"
_PYRFUME_BASE = f"https://raw.githubusercontent.com/pyrfume/pyrfume-data/{_PYRFUME_COMMIT}"


def _pyrfume(collection: str, table: str, sha256: str, description: str) -> DataSource:
    return DataSource(
        name=f"pyrfume-{collection}-{table}",
        url=f"{_PYRFUME_BASE}/{collection}/{table}.csv",
        filename=f"pyrfume_{collection}_{table}.csv",
        sha256=sha256,
        licence="no licence file; source terms apply",
        homepage=f"https://github.com/pyrfume/pyrfume-data/tree/{_PYRFUME_COMMIT}/{collection}",
        redistribution=Redistribution.DERIVED_ONLY,
        description=description,
    )


PYRFUME_SOURCES = (
    _pyrfume(
        "leffingwell",
        "molecules",
        "a06841a275c35b9db9253a24ac913ad97bf39f2c778e4f8a5c4df641e7dc0fa6",
        "Leffingwell: structures by stimulus id.",
    ),
    _pyrfume(
        "leffingwell",
        "behavior",
        "afe0846b159ac00691ba4c07074829f7ff262b80fa32a3280661457153e70c41",
        "Leffingwell: 113 binary odour labels.",
    ),
    _pyrfume(
        "leffingwell",
        "stimuli",
        "ff4be9ba6a66523bc5a165ded09eee125ccb79d4988090d682b323d9331a44c8",
        "Leffingwell: stimulus to PubChem id.",
    ),
    _pyrfume(
        "goodscents",
        "molecules",
        "0d9bd38c54a40a051ae7b771d51f11ac1fcf021e0369fc53583e5f634e6e8bb4",
        "Goodscents: isomeric structures by PubChem id.",
    ),
    _pyrfume(
        "goodscents",
        "behavior",
        "18968aa66cab974ee2f942ad0abd0875ccf2bcc9501c1cb306a54bd639a22219",
        "Goodscents: free-text odour descriptors.",
    ),
    _pyrfume(
        "goodscents",
        "stimuli",
        "356cdd74a859ab1e8e061952dbb21587afc8981bb460cc670481d688afac923f",
        "Goodscents: record to PubChem id.",
    ),
)

# DREAM Olfactory Mixtures Prediction Challenge (2024): how different two mixtures of
# molecules smell to people, as a distance in [0, 1]. Training pairs come from four
# published psychophysics studies (Snitz 2013, Bushdid 2014, Ravia 2020); the hidden
# test set and the post-challenge validation set were collected for the challenge.
# Every team's test submission is included, so the leaderboard is recomputed rather
# than copied (journal E-026). The repository ships no licence file: treated like
# Pyrfume -- measure locally, publish only derived aggregates.
_DREAM_COMMIT = "d4294949fdc55d6bab145e8d100d58c87daf1bc6"
_DREAM_REPO = "https://github.com/Satarifard/DREAM-olfactory-mixtures-prediction-challenge"
_DREAM_BASE = (
    "https://raw.githubusercontent.com/Satarifard/DREAM-olfactory-mixtures-prediction-challenge/"
    f"{_DREAM_COMMIT}"
)


def _dream(name: str, path: str, sha256: str, description: str) -> DataSource:
    return DataSource(
        name=f"dream-{name}",
        url=f"{_DREAM_BASE}/{quote(path)}",
        filename=f"dream_{name.replace('-', '_')}.csv",
        sha256=sha256,
        licence="no licence file; source terms apply",
        homepage=f"{_DREAM_REPO}/tree/{_DREAM_COMMIT}",
        redistribution=Redistribution.DERIVED_ONLY,
        description=description,
    )


DREAM_SOURCES = (
    _dream(
        "train-mixtures",
        "Training_Dataset/Mixure_Definitions_Training_set.csv",
        "a1bb25e5fcc712143c5d9060b71f90235044a543f2dbd2f72c2a8c158f5d76cf",
        "DREAM mixtures: training mixtures as lists of PubChem ids.",
    ),
    _dream(
        "train-distances",
        "Training_Dataset/TrainingData_mixturedist.csv",
        "28ef260ce719be120dc3bd73062126511e229c278dde4df04186e8ddc4fe2fb2",
        "DREAM mixtures: 730 training pairs with perceptual distance.",
    ),
    _dream(
        "test-mixtures",
        "Test_Dataset/Test_set_Mixure_Definitions.csv",
        "be8bbadd23f46f0725c8b9050c184dd908950604342a05fbfe06bd01cee97ba8",
        "DREAM mixtures: test mixtures.",
    ),
    _dream(
        "test-distances",
        "Test_Dataset/Test_set_mixturedist.csv",
        "b8953a3895d8168ab318805ecb63a0b5fc3e97ac601740301db3f7c9814563e3",
        "DREAM mixtures: 46 test pairs, the challenge's hidden answers.",
    ),
    _dream(
        "validation-mixtures",
        "Validation_Dataset/Mixure_Definitions_Validation_set.csv",
        "db1b357a63fe8b6ab262365091b02dadeb5ee6037c5f12eb858ad0f422dcbc37",
        "DREAM mixtures: post-challenge validation mixtures.",
    ),
    _dream(
        "validation-ratings",
        "Validation_Dataset/Dream_validation_TestRetest.csv",
        "ca8691bacd8ba8beb14027b377146e9a334d5530e328333b81ab0374fa435a22",
        "DREAM mixtures: validation ratings, 16 people rating each pair twice.",
    ),
    _dream(
        "molecules",
        "PostChallenge_Model/Dataset/cid_to_smiles.csv",
        "3555cd3be1f269afd39a2631a1b13d4d359c1330cfb7b02a84bbc0f00c6a6285",
        "DREAM mixtures: SMILES for every PubChem id used.",
    ),
    _dream(
        "test-baselines",
        "Predictions/Test_set_SOTA_Ensemble_Post_Challenge_Predictions.csv",
        "e51906604fee660f2a7ddc516b60bad83f33c869877b7f8d2f756c5402fe5a7e",
        "DREAM mixtures: organisers' baselines and post-challenge ensemble on the test set.",
    ),
    _dream(
        "test-top6",
        "Predictions/Test_set_Prediction_top6_Teams.csv",
        "f04876bda62b05e7dd933f61dd7333a5489e45b549f72d6027ff989b1bcb327f",
        "DREAM mixtures: top-6 test predictions; its rows label the baselines file.",
    ),
)

# Team name as it appears in the file name -> checksum. Order does not matter.
DREAM_TEAMS: dict[str, str] = {
    "ChemSenSim Lab": "6c214fcfb18d65952613c0caf5f5d121b37a94ae605f028d54b495a689c47723",
    "D2Smell": "4b0afcc54f3a52733ba8cd846f19302b4ec1d0d59ff9a64fa9d942dad74923cd",
    "ISIK2024": "67e2d56e775c75a2b119df2582be90e0a1173d3181e3a7297a274606f21b0f73",
    "KutumLab-olfa": "47c9e6ff017a12f5826e6683f445781c791cf0dbeac5941cad56adc5b538cf9a",
    "Metformin-121": "1520526424a674aa89df7592eae511ef3c8eaa0f24ffbf7e1ccf49dd6158ae73",
    "OlfaLab": "d8ffa0fd3a8f5a69e8cb789210e390d708de6cbb677598a7d642604f4cf668de",
    "Olfactory24UNIBA": "1813d904ae5720ac76f8c7ea537e0d65776604b07aea2daaca26804bbfb6d367",
    "PL21": "944574b504e9b9424d4da5894f22fa05a9c2cb8efafd14ffd0f78daeee84091c",
    "Tamarin": "3f11012d64ac3f2a0d7a2c4ce01b0a4ddefb8e14e9845314fd7a5af93a3fe831",
    "UMich CASI": "6089a81a9f6b1a17a9b51674ab5606e8ed1b5cdd02f1110b1a3f80fd35726b08",
    "adomasvt": "8a49a6786b8f63f5572ae9478a542b20271e90647593fb84fd04e1d22ae2eabe",
    "belfaction": "879c7259e94700415f89c0edb7bf6e06189dc7c3cb2bcd71a3bd795e481de3ff",
    "gdmac": "c08ececd28dba70d85277be42bc2b35d0ae6c993e77b63d2e1d10f777b072556",
    "hugbart": "64171909a093ae9d23fa826c61db6bbd00b55550387b098bd665826037752221",
    "laurahsisson": "39e1590bcd59a3484958c6824781e2ae19d87c1570a3cf61e66639a5f4754574",
    "ruhallah1020": "dae5e57d5ccf029c9047799ead1ffa3471bb0960ea1c6656515616fcee73eb28",
    "smellycat": "e655e6c0896b2a15513fe9e8257ef47879e08b0ae4318315dc02ba27fe26ec8d",
    "vaixegex": "6affb3d17f5085a2af61f19d18be8d555f948eca1877da0e24f65618f85b9862",
    "who_nose": "1064ff9dd5ec8a1b0b8b2106ab0e6e2c4583f8cae073a2ff6a4325968128462d",
}


def dream_team_source_name(team: str) -> str:
    return "dream-submission-" + re.sub(r"[^a-z0-9]+", "-", team.lower()).strip("-")


DREAM_SUBMISSIONS = tuple(
    _dream(
        dream_team_source_name(team).removeprefix("dream-"),
        f"Predictions/all_test_set_submissions/Test_set_Submission_form_{team}.csv",
        sha256,
        f"DREAM mixtures: test submission of team {team}.",
    )
    for team, sha256 in DREAM_TEAMS.items()
)

# Phase 5, perfume note -> material -> molecule. This table is meant to be published,
# so every source behind it must allow republishing: CC0, public domain or CC BY, nothing
# else (ADR-0019). `OPEN_LICENCES` is the whole list, and a test holds the sources to it.
OPEN_LICENCES = frozenset({"CC0 1.0", "CC BY 4.0"})

_SCENTO_COMMIT = "a9064b5d75a9bf21be37825c1d2a69d4602a2df2"
_SCENTO_REPO = "https://huggingface.co/datasets/scento/perfume-database"
_OPENSCENT_COMMIT = "df80979b3fb92329715ec593822823d1d21db967"


def _scento(table: str, sha256: str, description: str) -> DataSource:
    return DataSource(
        name=f"scento-{table}",
        url=f"{_SCENTO_REPO}/resolve/{_SCENTO_COMMIT}/{table}.csv",
        filename=f"scento_{table}.csv",
        sha256=sha256,
        licence="CC BY 4.0",
        homepage=f"{_SCENTO_REPO}/tree/{_SCENTO_COMMIT}",
        redistribution=Redistribution.ALLOWED,
        description=description,
    )


def _openscent(table: str, path: str, sha256: str, description: str) -> DataSource:
    return DataSource(
        name=f"openscent-{table}",
        url=f"https://raw.githubusercontent.com/VanPez/openscent/{_OPENSCENT_COMMIT}/{path}",
        filename=f"openscent_{table}.tsv",
        sha256=sha256,
        licence="CC0 1.0",
        homepage=f"https://github.com/VanPez/openscent/tree/{_OPENSCENT_COMMIT}",
        redistribution=Redistribution.ALLOWED,
        description=description,
    )


NOTE_SOURCES = (
    _scento(
        "materials",
        "9b342c803f0b370e96106a4dff0ae56f1f5340bdc82c6e32d180473a9f31764c",
        "Scento: 420 perfume notes with aliases and origin (natural, accord, synthetic).",
    ),
    _scento(
        "perfumes",
        "726a1a2af8aef42d801b424b086415b50f6ca33dd2189d6fbd2bcbcb442bf8e5",
        "Scento: 1479 perfumes with their note pyramids.",
    ),
    _openscent(
        "evidence",
        "release/v1.0/evidence.tsv",
        "4c08d3d39c01e9794ea5fe03e12655b6218bc2b25c580f12302377b58bc5a593",
        "OpenScent v1.0: odour of a molecule with the patent or database quote behind it.",
    ),
    _openscent(
        "molecules",
        "release/v1.0/molecules.tsv",
        "3eb3bb6e7bb05f7e33f8e90ac4d90ddecde0e64109c7f36f19fb6a1c92f09f1c",
        "OpenScent v1.0: structures of its 1682 molecules.",
    ),
    _openscent(
        "materials",
        "corpus/catalog/materials.tsv",
        "7d3c972e147c3f2f7fa274a4eef8013332513a861d6160b4174a3f4d05dbf382",
        "OpenScent: commercial perfumery compounds with structures and trade names.",
    ),
)

REGISTRY: dict[str, DataSource] = {
    source.name: source
    for source in (
        OPENPOM_CURATED,
        *PYRFUME_SOURCES,
        *DREAM_SOURCES,
        *DREAM_SUBMISSIONS,
        *NOTE_SOURCES,
    )
}


def get(name: str) -> DataSource:
    """Look up a source by name, failing with the list of valid names."""
    try:
        return REGISTRY[name]
    except KeyError:
        known = ", ".join(sorted(REGISTRY)) or "<empty registry>"
        raise KeyError(f"Unknown source {name!r}. Known sources: {known}") from None
