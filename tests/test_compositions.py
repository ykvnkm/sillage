"""Reading perfume material compositions out of article XML, and the licence rule."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from sillage.data.compositions import (
    ARTICLES,
    COMPOSITIONS,
    CONSTITUENTS,
    STATED,
    Composition,
    CompositionError,
    article_source,
    load_article,
    read_composition,
)
from sillage.data.names import spellings
from sillage.data.note_links import BROAD_TAGS, COMPOUND_NOTES, QUOTES, SMELL_TAGS
from sillage.data.sources import NOTE_SOURCES, OPEN_LICENCES
from sillage.paths import project_root

TABLE = """
<table>
  <tr><th rowspan="2">Compound</th><th colspan="2">Share, %</th></tr>
  <tr><th>peel</th><th>leaf</th></tr>
  <tr><td colspan="3">Monoterpenes</td></tr>
  <tr><td>α–Pinene</td><td>20.5 ± 0.1</td><td>1</td></tr>
  <tr><td>Limonene</td><td>70,0b</td><td>2</td></tr>
  <tr><td>Linalool</td><td>tr</td><td>3</td></tr>
  <tr><td>Monoterpene hydrocarbons</td><td>90.5</td><td>3</td></tr>
  <tr><td>Total</td><td>90.5</td><td>6</td></tr>
</table>
"""


def article(licence: str, table: str = TABLE) -> str:
    return (
        '<article xmlns:xlink="http://www.w3.org/1999/xlink"><front><article-meta><permissions>'
        f'<license xlink:href="https://creativecommons.org/licenses/{licence}/4.0/"/>'
        "</permissions></article-meta></front><body><table-wrap>"
        f"{table}</table-wrap></body></article>"
    )


def test_shares_are_read_past_merged_cells_headings_and_subtotals() -> None:
    root = ET.fromstring(article("by"))
    shares = read_composition(root, Composition("Orange", "PMC0", 0, 0, 1))
    assert shares == {"α-Pinene": 20.5, "Limonene": 70.0}


def test_a_column_that_is_not_a_composition_is_refused() -> None:
    root = ET.fromstring(article("by"))
    with pytest.raises(CompositionError, match=r"add up to 3\.0%"):
        read_composition(root, Composition("Orange", "PMC0", 0, 0, 2, rows=(0, 5)))


def test_concentrations_are_turned_into_percent() -> None:
    root = ET.fromstring(article("by"))
    entry = Composition("Orange", "PMC0", 0, 0, 2, normalise=True)
    assert read_composition(root, entry) == pytest.approx(
        {"α-Pinene": 100 / 6, "Limonene": 200 / 6, "Linalool": 300 / 6}
    )


@pytest.mark.parametrize("licence", ["by-nc", "by-nd", "by-sa", "by-nc-nd"])
def test_an_article_that_restricts_reuse_is_refused(tmp_path: Path, licence: str) -> None:
    path = tmp_path / "article.xml"
    path.write_text(article(licence), "utf-8")
    with pytest.raises(CompositionError, match="restricts reuse"):
        load_article(path)


def test_an_article_without_a_licence_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "article.xml"
    path.write_text("<article><front><article-meta/></front></article>", "utf-8")
    with pytest.raises(CompositionError, match="no CC BY"):
        load_article(path)


def test_every_source_of_the_note_table_allows_publishing() -> None:
    sources = [*NOTE_SOURCES, *map(article_source, ARTICLES)]
    assert {source.licence for source in sources} <= OPEN_LICENCES
    assert all(re.fullmatch(r"[0-9a-f]{64}", source.sha256 or "") for source in sources)


def test_every_article_is_used_and_credited() -> None:
    used = {entry.article for entry in (*COMPOSITIONS, *STATED)}
    used |= {article for article, _, _ in CONSTITUENTS.values()}
    assert used == set(ARTICLES)
    credits = (project_root() / "docs" / "note-sources.md").read_text("utf-8")
    assert [article for article in ARTICLES if article not in credits] == []


def test_a_note_is_not_listed_twice_for_one_reason() -> None:
    measured = [entry.note for entry in (*COMPOSITIONS, *STATED)]
    assert len(measured) == len(set(measured))
    exact = set(SMELL_TAGS) | set(QUOTES) | set(COMPOUND_NOTES) | set(measured)
    assert not exact & set(BROAD_TAGS), "a wider word is for notes with nothing better"


@pytest.mark.parametrize(
    ("printed", "expected"),
    [
        ("Pinene<α->", "alpha-Pinene"),
        ("Farnesol<(2E,6E)->", "Farnesol"),
        ("Geranial; C10H16O", "Geranial"),
        ("β-Linalool / C10H18O", "beta-Linalool"),
        ("α-Santalol*", "alpha-Santalol"),
        ("Germacrene D [b]", "Germacrene D"),
        ("δ -cadinene", "delta-cadinene"),
        ("Costol 2 c", "Costol"),
        ("Linaloolacetate", "Linalyl acetate"),
        ("α-Citral (Geranial)", "Geranial"),
        ("(E)-cinnamaldehyde", "cinnamaldehyde"),
        ("2-Hexenal, (E)-", "2-Hexenal, (E)-"),
    ],
)
def test_printed_names_become_searchable(printed: str, expected: str) -> None:
    assert expected in spellings(printed)
