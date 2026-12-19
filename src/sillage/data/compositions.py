"""What natural perfume materials are made of, read from open-access articles.

Each material points at one table of one CC BY article: which table, which column holds
the compound names, which one the share. The articles are pinned like any other source --
a numbered version and a checksum -- so a column number means the same thing forever.

The parser refuses rather than guesses. The licence is read from the article itself, not
from a search filter, and a composition whose shares do not add up to roughly a whole is
an error: it means the column is not the one we think it is.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path

from sillage.data.sources import DataSource, Redistribution

_PMC = "https://pmc-oa-opendata.s3.amazonaws.com"

MIN_TOTAL, MAX_TOTAL = 60.0, 103.0
"""Accepted sum of shares, %. Articles omit unidentified peaks; rounding adds a little."""


class CompositionError(ValueError):
    """The article does not contain what the registry says it does."""


@dataclass(frozen=True, slots=True)
class Composition:
    """Where the composition of one material is written down."""

    note: str
    """Name of the note in Scento."""

    article: str
    table: int
    name_column: int
    share_column: int
    rows: tuple[int, int] | None = None
    """Half-open range of table rows, when one table holds several samples."""

    normalise: bool = False
    """The column holds concentrations, not percent: divide by their sum."""

    caveat: str | None = None
    """How the measured sample differs from the perfumery material."""


@dataclass(frozen=True, slots=True)
class StatedComposition:
    """Shares given in the prose of an article; `quote` must be found there verbatim."""

    note: str
    article: str
    quote: str
    shares: tuple[tuple[str, float], ...]
    caveat: str | None = None


@dataclass(frozen=True, slots=True)
class Attribution:
    """What CC BY asks to be shown next to the data."""

    article: str
    title: str
    authors: str
    journal: str
    year: str
    doi: str


# Article -> (version, sha256 of the XML).
ARTICLES: dict[str, tuple[int, str]] = {
    "PMC4665443": (1, "33bbe5366d4d0239da5c59fa67f204bb10cad0458fca5c51bb11c3b94e73cd29"),
    "PMC5471912": (1, "00ce9653d82377d3c2da4b25bc43758a9da60df91f7aa59262928cea9e6f83ae"),
    "PMC5668225": (1, "ef944204537e2fda1b824d4600c38da2e8c5bd1efa3c23ed314b4efbf524bb3a"),
    "PMC6124719": (1, "895d97260ffbb2d65215d2d2960866548e4de1f36bc3c003b710baeedb0471ec"),
    "PMC6259201": (1, "7636a0dfd25fdb4b2006d306bb1cfefb162ab81cfee2ef874cabd3cf9aefb0b3"),
    "PMC6263257": (1, "41d7b13fda3755c2f54f615dbfc37ecfab7ff0354fba73074b84e8bbaf263472"),
    "PMC6268320": (1, "157e9a6a5e7fa15a41e5d258bef985843483180b55a1f03f681fa7cc927b5c05"),
    "PMC6270488": (1, "6d1ecc4f1e40cc53c02695ba45f844227534f25a869558f2ecfa1eef59d62926"),
    "PMC6770194": (1, "4f1f624843181b69f5baa1e80eedac5f30afac8f782003dd76a272ec3aa8c608"),
    "PMC6930617": (1, "dcbfbc68e3eeb43f57f00df20177534176ac0a69a93f014f7cb1b62858b49161"),
    "PMC7235874": (1, "5597e92093604edfe4f2b3e8328f80d5221788839a103d603bef0cbd318b8ef8"),
    "PMC7411846": (1, "6a1b630cf2316ee6ca7d36a298f3da32abfe80e4aba6f904be115aaea0842029"),
    "PMC7698779": (1, "e4dc595dc69ae1093ac953f2983500e53d9f72f4095ff0f97cec4c507c56a4ee"),
    "PMC7728310": (1, "9bd29388438681cbba8e3176b72177421b405c7228da7b6c09523d82c5ec7a9e"),
    "PMC8123808": (1, "c8dab23508a2eeb8721f9907f4eed6d716f252151048082ebab377aa774ee68c"),
    "PMC8231200": (1, "566ba09bb2d905f7a363b2c2dc275a12f6f3b8ec57fda31d0bcef76c3b3a9300"),
    "PMC8231812": (1, "f098ef2ca5172fed091005ede767181507d6c783f36518fb61c1066b0bf3640f"),
    "PMC8400319": (1, "e6fe5a5092ddbc04ea45fc2be94a268928e25448d8fcd62484a32ded64a651b8"),
    "PMC8539845": (1, "079580ac7d177414a475d342c9f586c4273f86ed851bf7daa445f8b845a8e366"),
    "PMC9103706": (1, "49df57808470f7faef29d274cc3cdb6995a7ff67df4ff40107b123e505861c26"),
    "PMC9182578": (1, "4dfb3587bb017cd6b8e2fbd6b1f7219ff7b3cd0d4167b4434a68e822e80533aa"),
    "PMC9366514": (1, "7c8a92f8b8fca62e63b982b8ee95e4f2ef709365d3eb6adcd49ae9221eedf522"),
    "PMC9457828": (1, "b25fe65c67cda9e1583163585b1c13b4dad0129b75809c31bf59484e378a919b"),
    "PMC9495350": (1, "eee2d194cbae48c17d3f934a114b4f3a58700b36f39a14d814145c170f9fcd35"),
    "PMC9774158": (1, "028f4ce2e3b12e07f9799444b93c3ba6e20b23b19eef411455eed3681d77b921"),
    "PMC9863295": (1, "5d8b61f043348520e44dc2acf770201c9377a82761453fec724e98b3d592d308"),
    "PMC9921131": (1, "0191d5142bfda4459d2bae246520f4da4ece98193c92f4998ac0bd0b97cd5a61"),
    "PMC9952847": (1, "4bff6c1f68a2fba7ecabbb2173c8832164ef4978756c64048dcd33cab24f91d2"),
    "PMC9955810": (1, "fbeddf6479dc2f4311ae143459056796d2b85a306191972fbac53a2ea452fb10"),
    "PMC10135202": (1, "3c0ecf4bda13c40c6afa97e0f2795a26ac244e6c1d6524e3f96761d627a3f3cb"),
    "PMC10181112": (1, "56e94d65915ee35b98accc66039e059cf4727cb88ed9da26b0f992156104f35c"),
    "PMC10181471": (1, "be65112d62353523bc6f5a2711a88aa8f4b2c912eaf16f88e42fe13ab79a46b7"),
    "PMC10221542": (1, "71fcbd29a6b9d4f4179233f5ff5a84b7487e1356c9c6af3ac8c8f543eb4fef42"),
    "PMC10315745": (1, "ee9912bb5b3e60885be0ef2a6a4976fb7327bd50957a2a9fa5574482f4ce13d3"),
    "PMC10421490": (1, "2f4976ced6ea1c12399351f53a3efd31c3f1f6d328b5fe1c0d3dcb080da094dd"),
    "PMC10440142": (1, "d127f373a4f3e02f5ba86f4dee9ece4ab83695a07a30d5b267071b3acb7b44ee"),
    "PMC10574192": (1, "923aa9f679c475a911db7bb3f4a18ba8d958a04846f18d61e8db06ff13e85cf6"),
    "PMC10683214": (1, "5c2676d0adaf655f965973b2ee0180014ca21f87213147b96172f4943b98c7f0"),
    "PMC11213784": (1, "903cbfdd1950550f77615822a9ef7a12a98f139800a0f90b63182649b3304540"),
    "PMC11367054": (1, "b22d925ee4fbcb6f6211b8577916303eed44dfd0b62644340a85981cf3d80304"),
    "PMC11431795": (1, "4656658bd7fdfe780d5fc5d6c86710e981ab9241c0c9a88a06d744a34b005ceb"),
    "PMC11542896": (1, "134bebd045395f92c76eca2555dd204f087c01c2fd7f70dfbfd19fc019c20b35"),
    "PMC11545235": (1, "c4806c2aefb72971273b8decfae949ad9e40061d21e0d885597429de91654007"),
    "PMC11723110": (1, "2874ebed9e4d183dff1ecfde9d5f954e09b5c09c1bb3c3cb26773b831a3a7155"),
    "PMC11753448": (1, "3597b57e7a396ee5d84bd33e753d4da3fed8a075aff4a4bb02ec737e6709de8a"),
    "PMC12009618": (1, "84ad1c4d06e4ee6e169cf7957fc658a7d92a37c5fedf237685d787d64abf6293"),
    "PMC12193036": (1, "ae0a888ea4d43cee143f40c6db5c9f6f6bfa2c391e628d7c4846df00945ffd88"),
    "PMC12250438": (1, "2275326e1d50c50cd19d6e76ae256e9defcbaf4a4f8da5cded9fa9b6523c7ac8"),
    "PMC12348251": (1, "04a9157d6c758a3a45d0fce93f38526a186a94f44c45ebcd8e4ea0e8981f7c5e"),
    "PMC12451634": (1, "729f16bceecfd7f88333eed211c75d1e36e52efa9f58d17940fd94c1f8e949b6"),
    "PMC12473546": (1, "cc32093a06cf21ce8720427b87630fe0bf9da174d7bdd92a17289cac8eabfda6"),
    "PMC12783073": (1, "55d09c1e601b1c20fc86dba75fbeb95d60829642d2f4411342bb53ce1eb349ac"),
    "PMC12840717": (1, "cb389232f3dada5304bd2707e15ce2347f95de47a3aa53058e3ee14b9cf19c1e"),
    "PMC12844431": (1, "478a5395eb7892888ae0547272a03570dfaf2904068d03dc8e87a202ab902ab4"),
    "PMC12986586": (1, "e4be9419ea345fb6889949a84908a6d02f2084a4bcb9f6a60eb4d2f776f726ad"),
    "PMC13025174": (1, "0408aeb6df4cdc22a62a318e7a685b914dad0cd8db86a33f3c5dca2308b08812"),
    "PMC13030042": (1, "889f1c7d2954f5ce8a8863f3ec8ee38cf68fa820b17d031bf4967f60556cc22d"),
    "PMC13074686": (1, "445d5d1b178f5115d30a06d232a80c133068bfa6692f91c07ee9f8707f55a1ee"),
    "PMC13567403": (1, "951814e59b98170b981667ab85c375d4d665835e9d9ec654acb4fa89db57716b"),
    "PMC13695123": (1, "c6ba30a9fd7af324cdc504f30d1bf11bd333cccdbf2d3fc4d7a6ddb8dc687d28"),
}

COMPOSITIONS: tuple[Composition, ...] = (
    Composition("Bergamot", "PMC5668225", 2, 1, 3),
    Composition("Patchouli", "PMC9863295", 0, 0, 8),
    Composition("Rose", "PMC10440142", 0, 1, 3, rows=(1, 64)),
    Composition("Turkish Rose", "PMC10440142", 0, 1, 3, rows=(1, 64)),
    Composition("Jasmine", "PMC9182578", 0, 1, 5),
    Composition("Cedarwood", "PMC10421490", 0, 1, 5),
    Composition("Vetiver", "PMC12986586", 0, 4, 6),
    Composition("Mandarin", "PMC11367054", 0, 1, 8),
    Composition(
        "Tonka Bean", "PMC12840717", 0, 5, 4, rows=(2, 11), caveat="ethanol extract of the beans"
    ),
    Composition("Orange Blossom", "PMC6270488", 0, 1, 4),
    Composition("Neroli", "PMC10135202", 6, 2, 0),
    Composition("Bitter orange", "PMC6270488", 0, 1, 5),
    Composition("Bay", "PMC10135202", 4, 2, 0),
    Composition("Chamomile", "PMC10135202", 5, 2, 0),
    Composition("Rosewood", "PMC12844431", 0, 4, 5, caveat="only compounds above 1%"),
    Composition("Petitgrain", "PMC6270488", 0, 1, 6, caveat="oil of young leaves"),
    Composition("Lemon", "PMC12009618", 1, 0, 2),
    Composition("Lavender", "PMC7728310", 2, 3, 4),
    Composition(
        "Pink Pepper", "PMC6268320", 0, 3, 4, caveat="Schinus molle, fruits and leaves together"
    ),
    Composition("Cardamom", "PMC8123808", 0, 4, 2),
    Composition("Pepper", "PMC6930617", 0, 2, 6),
    Composition("Geranium", "PMC9457828", 0, 0, 4),
    Composition("Grapefruit", "PMC9955810", 1, 1, 8, rows=(2, 77)),
    Composition("Orange", "PMC9952847", 0, 0, 4),
    Composition("Cinnamon", "PMC12250438", 0, 1, 3),
    Composition("Ylang-Ylang", "PMC13030042", 1, 3, 4),
    Composition("Ginger", "PMC12348251", 0, 0, 3),
    Composition("Labdanum", "PMC8539845", 1, 1, 3),
    Composition("Nutmeg", "PMC10181112", 1, 1, 3, rows=(1, 44)),
    Composition("Frankincense", "PMC7235874", 1, 0, 9),
    Composition("Tuberose", "PMC6124719", 0, 0, 3, caveat="scent of the living flower"),
    Composition("Juniper", "PMC4665443", 0, 0, 2, rows=(1, 69)),
    Composition("Cypress", "PMC9103706", 1, 0, 4),
    Composition("Myrrh", "PMC11753448", 0, 1, 5, rows=(1, 29)),
    Composition("Osmanthus", "PMC6263257", 0, 1, 3),
    Composition("Clove", "PMC11723110", 0, 0, 2),
    Composition("Basil", "PMC13567403", 0, 4, 5),
    Composition("Coriander", "PMC8231812", 0, 1, 5),
    Composition("Clary Sage", "PMC10574192", 0, 1, 5, rows=(1, 48)),
    Composition("Sage", "PMC10181471", 0, 0, 2),
    Composition("Rosemary", "PMC12783073", 1, 3, 4),
    Composition("Thyme", "PMC12451634", 4, 1, 4),
    Composition("Mint", "PMC13074686", 4, 0, 3, rows=(2, 46)),
    Composition("Lime", "PMC6770194", 1, 0, 2),
    Composition("Cumin", "PMC12193036", 0, 1, 4),
    Composition("Caraway", "PMC6259201", 0, 0, 2),
    Composition("Lemongrass", "PMC11431795", 0, 3, 2),
    Composition("Litsea", "PMC9774158", 2, 2, 4),
    Composition("Galbanum", "PMC10683214", 1, 3, 2),
    Composition("Elemi", "PMC10315745", 0, 1, 2),
    Composition("Anise", "PMC11213784", 2, 0, 2),
    Composition(
        "Sandalwood", "PMC9366514", 1, 1, 4, caveat="young trees, wood induced by gas treatment"
    ),
    Composition("Vanilla", "PMC8231200", 0, 0, 2),
    Composition("Oud", "PMC11542896", 0, 1, 5),
    Composition(
        "Guaiac Wood", "PMC12844431", 1, 4, 6, rows=(2, 21), caveat="only compounds above 1%"
    ),
    Composition("Cypriol", "PMC12844431", 2, 7, 8, caveat="only compounds above 1%"),
    Composition("Davana", "PMC12844431", 2, 4, 5, caveat="only compounds above 1%"),
    Composition("Oakmoss", "PMC12844431", 0, 10, 11, caveat="absolute; only compounds above 1%"),
    Composition("Saffron", "PMC9495350", 3, 1, 6, normalise=True),
    Composition(
        "Magnolia", "PMC5471912", 0, 1, 6, caveat="scent of the living flower, Magnolia champaca"
    ),
    Composition("Gardenia", "PMC7411846", 0, 1, 4, caveat="scent of the living flower"),
    Composition("Freesia", "PMC7698779", 1, 4, 5, caveat="scent of the living flower"),
    Composition("Raspberry", "PMC8400319", 2, 1, 4, caveat="scent of the fresh fruit"),
    Composition(
        "Strawberry", "PMC13025174", 1, 0, 4, normalise=True, caveat="scent of the fresh fruit"
    ),
    Composition("Cherry", "PMC9921131", 1, 0, 2, normalise=True, caveat="scent of the fresh fruit"),
    Composition("Plum", "PMC11545235", 1, 0, 5, normalise=True, caveat="scent of the fresh fruit"),
    Composition("Tea", "PMC13695123", 1, 2, 7, normalise=True, caveat="scent of green tea leaves"),
)

STATED: tuple[StatedComposition, ...] = (
    StatedComposition(
        "Iris",
        "PMC12473546",
        "pallida essential oil had 61% cis-γ-irone, 34% cis-α-irone and 5% trans-α-irone",
        (("cis-γ-irone", 61.0), ("cis-α-irone", 34.0), ("trans-α-irone", 5.0)),
        caveat="irones only, the part of orris that smells",
    ),
)


# Compounds named in the article without shares: note -> (article, table, name column).
CONSTITUENTS: dict[str, tuple[str, int, int]] = {"Benzoin": ("PMC10221542", 0, 1)}


def article_source(article: str) -> DataSource:
    """The article as a downloadable, pinned source."""
    version, sha256 = ARTICLES[article]
    stem = f"{article}.{version}"
    return DataSource(
        name=article,
        url=f"{_PMC}/{stem}/{stem}.xml",
        filename=f"{stem}.xml",
        sha256=sha256,
        licence="CC BY 4.0",
        homepage=f"https://pmc.ncbi.nlm.nih.gov/articles/{article}/",
        redistribution=Redistribution.ALLOWED,
        description="Open-access article with the composition of a perfume material.",
    )


def load_article(path: Path) -> ET.Element:
    """Parse an article and refuse it unless its own licence is CC BY without restrictions."""
    root = ET.parse(path).getroot()
    licence = _licence_text(root)
    if re.search(r"by-n[cd]|by-sa|non-?commercial|no-?deriv|share ?alike", licence):
        raise CompositionError(f"{path.name}: the licence restricts reuse")
    if "creativecommons.org/licenses/by/" not in licence:
        raise CompositionError(f"{path.name}: no CC BY licence in the article")
    return root


def read_composition(root: ET.Element, entry: Composition) -> dict[str, float]:
    """Compound name as printed -> share in percent."""
    tables = list(root.iter("table-wrap"))
    if entry.table >= len(tables):
        raise CompositionError(f"{entry.note}: no table {entry.table} in {entry.article}")
    start, stop = entry.rows or (0, None)

    shares: dict[str, float] = {}
    for row in _grid(tables[entry.table])[start:stop]:
        if max(entry.name_column, entry.share_column) >= len(row):
            continue
        name, share = row[entry.name_column].strip(), _number(row[entry.share_column])
        # A section heading spans the whole row; a subtotal names a class, not a compound.
        if share is None or not re.search(r"[A-Za-z]{3}", name) or _CLASS_ROW.search(name):
            continue
        shares[name] = shares.get(name, 0.0) + share

    total = sum(shares.values())
    if entry.normalise and total > 0:
        return {name: 100 * share / total for name, share in shares.items()}
    if not MIN_TOTAL <= total <= MAX_TOTAL:
        raise CompositionError(f"{entry.note}: shares in {entry.article} add up to {total:.1f}%")
    return shares


def read_constituents(root: ET.Element, table: int, name_column: int) -> list[str]:
    """Compound names from a table that gives no shares; its first row is the header."""
    rows = _grid(list(root.iter("table-wrap"))[table])[1:]
    return list(dict.fromkeys(row[name_column].strip() for row in rows if len(row) > name_column))


def read_stated(root: ET.Element, entry: StatedComposition) -> dict[str, float]:
    if entry.quote not in _text(root):
        raise CompositionError(f"{entry.note}: the quote is not in {entry.article}")
    return dict(entry.shares)


def attribution(root: ET.Element, article: str) -> Attribution:
    meta = root.find(".//article-meta")
    if meta is None:
        raise CompositionError(f"{article}: no article metadata")
    authors = [
        " ".join(filter(None, (name.findtext("surname"), name.findtext("given-names"))))
        for name in meta.iterfind("contrib-group/contrib[@contrib-type='author']/name")
    ]
    title, year = meta.find(".//article-title"), meta.find("pub-date/year")
    return Attribution(
        article=article,
        title=_text(title) if title is not None else "",
        authors=", ".join(authors[:3]) + (" et al." if len(authors) > 3 else ""),
        journal=root.findtext(".//journal-title") or "",
        year=(year.text or "") if year is not None else "",
        doi=next((i.text or "" for i in meta.iter("article-id") if _is_doi(i)), ""),
    )


_CLASS_ROW = re.compile(
    r"\btotal\b|\byield\b|^essential oil|\b(?:un)?identified\b|\bunknown\b|^NI\b|\bothers?\b|"
    r"hydrocarbons?\b|\boxygenated\b|terpenes$|terpenoids?$|^sesquiterpens$|"
    r"^(?:(?:terpenic )?alcohols|aldehydes|esters|ethers|ketones|acids|alkanes|"
    r"terpene oxides|aliphatic aldehydes|ether oxides?|sesquiterpene alcohols?|lactones?|"
    r"fatty acids?|phenols|furans?|norisoprenoids)\b[^,-]*$",
    re.IGNORECASE,
)


def _is_doi(element: ET.Element) -> bool:
    return element.get("pub-id-type") == "doi"


def _licence_text(root: ET.Element) -> str:
    """Licence links and wording. Publishers keep them in different places."""
    found = []
    for permissions in root.iterfind(".//article-meta/permissions"):
        for element in permissions.iter():
            found += [*element.attrib.values(), element.text or "", element.tail or ""]
    return " ".join(found).lower()


def _text(element: ET.Element) -> str:
    """All text inside, with typographic dashes turned into the one on the keyboard."""
    joined = " ".join("".join(element.itertext()).split())
    return re.sub("[\u2010-\u2015\u2212]", "-", joined)


def _number(text: str) -> float | None:
    """Leading number of a cell: "39.28 ± 0.4", "0.12b", "<0.1", "47.88%"."""
    match = re.match(
        r"[<~]?\s*(\d{1,5}(?:[.,]\d+)?)\s*(?:%|±.*|\(.*|[a-zA-Z*,]{1,4})?$", text.strip()
    )
    return float(match[1].replace(",", ".")) if match else None


def _grid(table: ET.Element) -> list[list[str]]:
    """Table rows with merged cells repeated, so a column number means one thing."""
    grid: list[list[str]] = []
    carried: dict[int, tuple[str, int]] = {}
    for tr in table.iter("tr"):
        cells = [cell for cell in tr if cell.tag in ("td", "th")]
        row: list[str] = []
        while cells or len(row) in carried:
            column = len(row)
            if column in carried:
                text, left = carried.pop(column)
                if left > 1:
                    carried[column] = (text, left - 1)
                row.append(text)
                continue
            cell = cells.pop(0)
            text = _text(cell)
            rowspan = int(cell.get("rowspan") or 1)
            for offset in range(int(cell.get("colspan") or 1)):
                if rowspan > 1:
                    carried[column + offset] = (text, rowspan - 1)
                row.append(text)
        grid.append(row)
    return grid
