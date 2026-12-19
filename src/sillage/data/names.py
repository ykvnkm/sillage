"""Compound names as articles print them -> names a chemical database understands."""

from __future__ import annotations

import re

_GREEK = {
    "α": "alpha",
    "β": "beta",
    "γ": "gamma",
    "δ": "delta",
    "Δ": "delta",
    "ε": "epsilon",
    "τ": "tau",
    "ω": "omega",
}
# Misprints, and names PubChem answers with a different compound. Found by comparing the
# structures with the molecular formulas printed in the same tables (journal E-031).
_CORRECTIONS = {
    "(Z)-methyl jasmonate": "Methyl jasmonate",
    "2-Methylbutanoate": "2-Methylbutanoic acid",
    "Nononal": "Nonanal",
    "Pentacosanol": "1-Pentacosanol",
    "7-Methyl-3-methyleneoct-6-enal": "7-methyl-3-methylideneoct-6-enal",
    "Linaloolacetate": "Linalyl acetate",
    "Hexadecanic acid": "Hexadecanoic acid",
    "Germacerene D": "Germacrene D",
    "β-Caryophellene": "Caryophyllene",
    "(E)-β-caryopyhllene": "Caryophyllene",
    "β-Phenyl ethyl tiglate": "Phenethyl tiglate",
    "(E, Z)-2,6-Nonadiena": "2,6-Nonadienal",
    "thujene": "alpha-Thujene",
    "δ -Caren": "3-Carene",
    "Humulen": "Humulene",
    "Myrtenylacetate": "Myrtenyl acetate",
    "AngelylAngelate": "Angelyl angelate",
    "Methallylangelate": "Methallyl angelate",
    "Terpinylacetate<α->": "alpha-Terpinyl acetate",
    "1,2-Epoxylinalool": "6-methyl-2-(oxiran-2-yl)hept-5-en-2-ol",
}
_NO_MATCH = {"β-Agarofuran", "Dehydro-aromadendrene"}

_FORMULA = re.compile(r"\s*[;/(]\s*C\d+H\d+[A-Z0-9]*\)?\s*$")
_FOOTNOTE = re.compile(r"\s*(?:\[[a-z0-9]{1,2}\]|[*†‡§#]+|(?:\s\d)?\s[bc])\s*$")
_INVERTED_STEREO = re.compile(r"^(?P<name>.+?)<(?P<prefix>[^>]+?)-?>$")
# "(E)-", "(2E,6E)-", "trans-", "d-", "L-(-)-", "(+)-"
_STEREO = re.compile(
    r"^(?:\((?:\d*[EZRS]\d*|[+-]|±|\+/-|,|\s)+\)-?|(?:cis|trans|[EZDLdl]|endo|exo)-)+(?=\w|\()"
)


def spellings(name: str) -> list[str]:
    """Spellings to look up, the closest to the original first.

    The last ones drop stereochemistry. The odour model does not see it either, so a
    match without it is the same molecule to everything downstream.
    """
    clean = " ".join(name.replace("’", "'").replace("′", "'").split())
    clean = _FOOTNOTE.sub("", _FORMULA.sub("", clean))
    if clean in _NO_MATCH:
        return []
    clean = _CORRECTIONS.get(clean, clean)
    if inverted := _INVERTED_STEREO.match(clean):  # Pinene<α-> in NIST exports
        clean = f"{inverted['prefix']}-{inverted['name']}"
    clean = re.sub(r"([αβγδΔετω])\s*-\s*", r"\1-", clean)
    for letter, word in _GREEK.items():
        clean = clean.replace(letter, word)

    flat = _STEREO.sub("", clean)
    without_note = re.sub(r"\s*\([^()]*\)$", "", flat)  # "Citral (Geranial)"
    inside = re.search(r"\(([A-Za-z][^()]{4,})\)$", clean)
    found = [clean, flat, without_note, inside[1] if inside else ""]
    return [spelling for spelling in dict.fromkeys(found) if len(spelling) > 2]
