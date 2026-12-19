"""Build the table note -> molecules from openly licensed sources.

    uv run sillage-data fetch
    uv run python scripts/build_note_materials.py

The first run asks PubChem for about 1500 compound names, roughly ten minutes; answers are
kept in data/interim, later runs take seconds.

Writes data/processed/note_materials.csv (one row per note and molecule, not in git),
results/note_coverage.csv (how well each note is covered) and docs/note-sources.md
(attribution required by CC BY).
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from rdkit import Chem, RDLogger

from sillage.data.compositions import (
    ARTICLES,
    COMPOSITIONS,
    CONSTITUENTS,
    STATED,
    article_source,
    attribution,
    load_article,
    read_composition,
    read_constituents,
    read_stated,
)
from sillage.data.download import fetch
from sillage.data.names import spellings
from sillage.data.note_links import (
    BROAD_TAGS,
    COMPOUND_NOTES,
    LILY_OF_THE_VALLEY,
    QUOTES,
    SMELL_TAGS,
    LinkKind,
)
from sillage.data.sources import get
from sillage.paths import data_dir, project_root, raw_data_dir

RDLogger.DisableLog("rdApp.*")

PUBCHEM = "https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name"
REQUESTS_PER_SECOND = 4  # PubChem allows five
STRENGTH = list(LinkKind)


def main() -> int:
    articles = raw_data_dir() / "articles"
    roots = {}
    for article in ARTICLES:
        roots[article] = load_article(fetch(article_source(article), dest_dir=articles).path)

    notes = table("scento-materials").set_index("name")
    perfumes = table("scento-perfumes")
    mentions = Counter(
        note.strip() for row in perfumes["notes"] for note in row.split(";") if note.strip()
    )

    rows = [*composition_rows(roots, notes), *described_rows(), *compound_rows()]
    unknown = {row["note"] for row in rows} - set(notes.index)
    if unknown:
        raise SystemExit(f"notes missing from Scento: {sorted(unknown)}")

    resolve_names(rows)
    links = pd.DataFrame(rows).drop_duplicates(["note", "link", "compound", "source"])
    links.insert(1, "origin", links["note"].map(notes["origin"]))
    out = data_dir() / "processed" / "note_materials.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    links.to_csv(out, index=False)

    coverage = summarise(links, notes, mentions)
    coverage.to_csv(project_root() / "results" / "note_coverage.csv", index=False)
    write_attribution(roots)
    report(links, coverage)
    return 0


def table(name: str) -> pd.DataFrame:
    path = fetch(get(name)).path
    separator = "\t" if path.suffix == ".tsv" else ","
    return pd.read_csv(path, sep=separator, dtype=str, keep_default_na=False)


def composition_rows(roots: dict, notes: pd.DataFrame) -> list[dict]:
    rows = []
    for entry in (*COMPOSITIONS, *STATED):
        read = read_stated if entry in STATED else read_composition
        imitates = notes.loc[entry.note, "origin"] == "accord"
        for compound, share in read(roots[entry.article], entry).items():
            rows.append(
                {
                    "note": entry.note,
                    "link": LinkKind.PROFILE if imitates else LinkKind.COMPOSITION,
                    "compound": compound,
                    "share": round(share, 4),
                    "source": entry.article,
                    "caveat": entry.caveat or "",
                }
            )
    for note, (article, number, column) in CONSTITUENTS.items():
        for compound in read_constituents(roots[article], number, column):
            rows.append(
                {
                    "note": note,
                    "link": LinkKind.CONSTITUENT,
                    "compound": compound,
                    "source": article,
                }
            )
    return rows


def described_rows() -> list[dict]:
    evidence = table("openscent-evidence").set_index("evidence_id")
    molecules = table("openscent-molecules").set_index("molecule_id")
    patents = evidence[evidence["source_type"].str.startswith("patent")]

    def described(note: str, link: LinkKind, records: pd.DataFrame) -> list[dict]:
        records = records.drop_duplicates("molecule_id")
        return [
            {
                "note": note,
                "link": link,
                "compound": molecules.loc[molecule, "label"],
                "smiles": molecules.loc[molecule, "smiles"],
                "source": f"openscent:{evidence_id}",
            }
            for evidence_id, molecule in records["molecule_id"].items()
        ]

    rows = []
    for tags, link in ((SMELL_TAGS, LinkKind.SMELL), (BROAD_TAGS, LinkKind.BROAD)):
        for note, tag in tags.items():
            rows += described(note, link, patents[patents["tag"] == tag])
    valley = patents["descriptor_span"].str.lower().isin(LILY_OF_THE_VALLEY)
    rows += described("Lily of the Valley", LinkKind.SMELL, patents[valley])

    for note, (word, ids) in QUOTES.items():
        records = evidence.loc[list(ids)]
        silent = records[~records["quote"].str.contains(word, case=False, regex=True)]
        if len(silent):
            raise SystemExit(f"{note}: no such word in {list(silent.index)}")
        rows += described(note, LinkKind.SMELL, records)
    return rows


def compound_rows() -> list[dict]:
    return [
        {"note": note, "link": LinkKind.COMPOUND, "compound": compound, "source": "pubchem"}
        for note, compound in COMPOUND_NOTES.items()
    ]


def resolve_names(rows: list[dict]) -> None:
    """Fill in structures: the CC0 catalogue first, then PubChem, which is public domain."""
    catalogue = {}
    for row in table("openscent-materials").itertuples():
        trade = re.split(r"\s*\|+\s*", row.commercial_names)
        for name in (row.common_name, row.pubchem_title, *trade):
            if name and row.smiles:
                catalogue.setdefault(name.casefold(), row.smiles)

    names = sorted({row["compound"] for row in rows if "smiles" not in row})
    found = PubChem().resolve_all(names, catalogue)
    for row in rows:
        smiles = row.get("smiles") or found.get(row["compound"])
        molecule = Chem.MolFromSmiles(smiles) if smiles else None
        row["smiles"] = Chem.MolToSmiles(molecule) if molecule else ""
        row["inchikey"] = Chem.MolToInchiKey(molecule) if molecule else ""


class PubChem:
    """Name -> SMILES with every answer, including "no such name", kept on disk."""

    def __init__(self) -> None:
        self._path = data_dir() / "interim" / "note_compounds_pubchem.json"
        self._answers: dict[str, str | None] = (
            json.loads(self._path.read_text("utf-8")) if self._path.exists() else {}
        )
        self._lock = threading.Lock()
        self._next = 0.0

    def resolve_all(self, names: list[str], catalogue: dict[str, str]) -> dict[str, str]:
        def resolve(name: str) -> str | None:
            for spelling in spellings(name):
                smiles = catalogue.get(spelling.casefold()) or self._ask(spelling)
                if smiles:
                    return smiles
            return None

        try:
            with ThreadPoolExecutor(4) as pool:
                answers = list(pool.map(resolve, names))
        finally:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            self._path.write_text(json.dumps(self._answers, ensure_ascii=False, indent=0), "utf-8")
        return {name: smiles for name, smiles in zip(names, answers, strict=True) if smiles}

    def _ask(self, name: str) -> str | None:
        if name in self._answers:
            return self._answers[name]
        body = urllib.parse.urlencode({"name": name}).encode()
        request = urllib.request.Request(
            f"{PUBCHEM}/property/SMILES/JSON", body, {"User-Agent": "research-script/0.1"}
        )
        for attempt in range(5):
            self._wait()
            try:
                with urllib.request.urlopen(request, timeout=30) as response:
                    properties = json.load(response)["PropertyTable"]["Properties"]
                answer = properties[0].get("SMILES") if properties else None
                break
            except urllib.error.HTTPError as error:
                if error.code in (400, 404):  # no such name, or not a name at all
                    answer = None
                    break
                if (error.code != 429 and error.code < 500) or attempt == 4:
                    raise
            except OSError:
                if attempt == 4:
                    raise
            time.sleep(2**attempt)
        with self._lock:
            self._answers[name] = answer
        return answer

    def _wait(self) -> None:
        with self._lock:
            slot = max(self._next, time.monotonic())
            self._next = slot + 1 / REQUESTS_PER_SECOND
        time.sleep(max(0.0, slot - time.monotonic()))


def summarise(links: pd.DataFrame, notes: pd.DataFrame, mentions: Counter) -> pd.DataFrame:
    """One row per note: its strongest link and how much of it has a structure."""
    rows = []
    for note in notes.index:
        mine = links[links["note"] == note]
        kinds = set(mine["link"])
        best = next((kind for kind in STRENGTH if kind in kinds), None)
        chosen = mine[mine["link"] == best] if best else mine
        known = chosen[chosen["smiles"] != ""]
        shares = chosen["share"].sum() if best in STRENGTH[:2] else None
        rows.append(
            {
                "note": note,
                "origin": notes.loc[note, "origin"],
                "mentions": mentions[note],
                "link": best or "",
                "molecules": known["inchikey"].nunique(),
                "compounds": len(chosen),
                "share_with_structure": known["share"].sum() / shares if shares else None,
            }
        )
    frame = pd.DataFrame(rows).sort_values(["mentions", "note"], ascending=[False, True])
    return frame.round({"share_with_structure": 3})


def write_attribution(roots: dict) -> None:
    lines = [
        "# Sources of the note table",
        "",
        "Generated by `scripts/build_note_materials.py`. Compositions were read from the tables "
        "of the articles below; compound names were matched to structures, shares given as "
        "concentrations were converted to percent.",
        "",
        "- Notes and pyramids: Scento, https://www.scento.com/perfume-database, CC BY 4.0.",
        "- Smell of molecules: OpenScent v1.0, https://github.com/VanPez/openscent, CC0 1.0.",
        "- Structures by name: PubChem, public domain.",
        "",
        "| Notes | Article | Licence |",
        "| --- | --- | --- |",
    ]
    used: dict[str, list[str]] = {}
    for entry in (*COMPOSITIONS, *STATED):
        used.setdefault(entry.article, []).append(entry.note)
    for note, (article, _, _) in CONSTITUENTS.items():
        used.setdefault(article, []).append(note)
    for article, names in sorted(used.items(), key=lambda item: item[1]):
        a = attribution(roots[article], article)
        lines.append(
            f"| {', '.join(names)} | {a.authors} {a.title}. *{a.journal}*, {a.year}. "
            f"[doi:{a.doi}](https://doi.org/{a.doi}), {article} | CC BY |"
        )
    (project_root() / "docs" / "note-sources.md").write_text("\n".join(lines) + "\n", "utf-8")


def report(links: pd.DataFrame, coverage: pd.DataFrame) -> None:
    total = coverage["mentions"].sum()
    print(f"{len(links)} links, {links['inchikey'].replace('', None).nunique()} molecules")
    for kind in [*STRENGTH, ""]:
        part = coverage[(coverage["link"] == kind) & (coverage["mentions"] > 0)]
        share = part["mentions"].sum() / total
        print(f"{kind or 'nothing':12} {len(part):4} notes {share:6.1%} of mentions")
    measured = coverage.dropna(subset=["share_with_structure"])
    print(
        f"median share of a composition with a structure: "
        f"{measured['share_with_structure'].median():.1%}"
    )


if __name__ == "__main__":
    sys.exit(main())
