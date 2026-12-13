"""A name or a SMILES string in, an honest odour report out.

The order of the steps is the design:

1. **Resolve the input.** A known name from the local directory first (instant, no
   network), then SMILES, then an online lookup for names the directory lacks. Text
   that is neither is refused before anything else runs.
2. **Check scope.** A salt, an inorganic or a bromine compound is refused *before*
   the model is called, so no number about it ever exists to leak into a response.
3. **Predict**, and attach the context that makes the prediction readable: what the
   molecule is called, which known molecules it resembles, what experts said if this
   one is already known, and what the model could not see.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from sillage.domain import (
    Caveat,
    InvalidMolecule,
    Molecule,
    MoleculeNames,
    OdorReport,
    Refusal,
    RefusalReason,
    looks_like_name,
)
from sillage.domain.ports import (
    MoleculeReader,
    NameDirectory,
    NameLookupUnavailable,
    NameResolver,
    OdorMap,
    OdorPredictor,
    ReferenceLibrary,
    ScopePolicy,
)

MAX_INPUT_LENGTH = 500
"""Characters. Everything the model is defined for (up to 400 Da) fits in about a
hundred; the limit exists so that a public endpoint cannot be handed a megabyte of
text to parse."""

DEFAULT_NEIGHBOURS = 5


@dataclass(frozen=True, slots=True)
class Resolved:
    """What a line of input turned out to be, before any prediction."""

    molecule: Molecule
    names: MoleculeNames | None
    kind: str
    matched: str | None = None


@dataclass(frozen=True, slots=True)
class PredictOdor:
    reader: MoleculeReader
    scope: ScopePolicy
    predictor: OdorPredictor
    references: ReferenceLibrary
    names: NameDirectory | None = None
    resolver: NameResolver | None = None
    odor_map: OdorMap | None = None

    def __call__(self, text: str, *, neighbours: int = DEFAULT_NEIGHBOURS) -> OdorReport | Refusal:
        resolved = self.read(text)
        if isinstance(resolved, Refusal):
            return resolved
        molecule = resolved.molecule

        caveats = ()
        if molecule.has_stereo:
            caveats = (
                Caveat.STEREO_UNRELIABLE if self.predictor.sees_stereo else Caveat.STEREO_DISCARDED,
            )
        return OdorReport(
            molecule=molecule,
            profile=self.predictor.predict(molecule),
            neighbours=tuple(
                replace(n, names=self._names_of(n.smiles))
                for n in self.references.nearest(molecule, neighbours)
            ),
            known=self.references.lookup(molecule),
            caveats=caveats,
            model_name=self.predictor.name,
            names=resolved.names,
            query_kind=resolved.kind,
            matched_name=resolved.matched,
            map_position=(
                None
                if self.odor_map is None
                else self.odor_map.locate(self.predictor.embed(molecule))
            ),
        )

    def read(self, text: str) -> Resolved | Refusal:
        """Steps 1 and 2: the molecule a line of input names, or why there is none.

        Shared with mixture comparison, so one molecule is accepted or refused the same
        way wherever it is typed."""
        text = text.strip()
        if not text:
            return Refusal(RefusalReason.INVALID_INPUT, "empty input")
        if len(text) > MAX_INPUT_LENGTH:
            return Refusal(
                RefusalReason.INVALID_INPUT,
                f"input is {len(text)} characters long, the limit is {MAX_INPUT_LENGTH}",
            )
        resolved = self._resolve(text)
        if isinstance(resolved, Refusal):
            return resolved
        refusal = self.scope.check(resolved.molecule)
        return resolved if refusal is None else refusal

    def _resolve(self, text: str) -> Resolved | Refusal:
        # Matching folds a name to letters and digits, so a SMILES string folds too:
        # C(=CC(=O)O)C(=O)O became "koko" and hit a synonym of a different molecule.
        # Text that reads as SMILES is therefore parsed first, and looked up as a name
        # only if it does not parse ("E330" is both SMILES-like and a name).
        name_like = looks_like_name(text)
        if name_like and (found := self._find(text)) is not None:
            return found

        try:
            molecule = self.reader.read(text)
        except InvalidMolecule as error:
            if not name_like:
                found = self._find(text)
                return (
                    found if found is not None else Refusal(RefusalReason.INVALID_INPUT, str(error))
                )
        else:
            return Resolved(molecule, self._names_of(molecule.smiles), "smiles")

        if self.resolver is None:
            return Refusal(RefusalReason.UNKNOWN_NAME, f"no molecule called {text!r} is known")
        try:
            found = self.resolver.resolve(text)
        except NameLookupUnavailable as error:
            return Refusal(RefusalReason.NAME_LOOKUP_UNAVAILABLE, str(error))
        if found is None:
            return Refusal(RefusalReason.UNKNOWN_NAME, f"no molecule called {text!r} is known")

        smiles, names = found
        try:
            molecule = self.reader.read(smiles)
        except InvalidMolecule as error:
            return Refusal(RefusalReason.UNKNOWN_NAME, str(error))
        # The local directory knows the Russian name; the online service does not.
        return Resolved(molecule, self._names_of(molecule.smiles) or names, "name", names.en)

    def _find(self, text: str) -> Resolved | None:
        if self.names is None or (found := self.names.find(text)) is None:
            return None
        smiles, names, matched = found
        return Resolved(self.reader.read(smiles), names, "name", matched)

    def _names_of(self, smiles: str) -> MoleculeNames | None:
        return None if self.names is None else self.names.names_of(smiles)
