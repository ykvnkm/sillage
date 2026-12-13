"""Two mixtures compared: how differently people would find they smell.

A mixture is what a person types: a list of molecules, by name or SMILES. Each line
is read the way a single prediction reads it, with the same refusals; a refused
molecule is left out of its mixture and shown as left out, never silently dropped.
The distance is on the people's scale of the DREAM mixtures data (0 the same, 1 as
different as it gets) and comes with the error the method makes on studies it has
not seen (journal E-027).
"""

from __future__ import annotations

from dataclasses import dataclass

from sillage.domain.molecule import Molecule
from sillage.domain.names import MoleculeNames
from sillage.domain.report import Refusal


@dataclass(frozen=True, slots=True)
class MixtureComponent:
    """One line of a mixture as typed, and what became of it."""

    query: str
    molecule: Molecule | None = None
    names: MoleculeNames | None = None
    refusal: Refusal | None = None
    repeated: bool = False
    """The same molecule is already in this mixture: counted once."""

    @property
    def counted(self) -> bool:
        return self.molecule is not None and not self.repeated


@dataclass(frozen=True, slots=True)
class MixtureComparison:
    first: tuple[MixtureComponent, ...]
    second: tuple[MixtureComponent, ...]
    distance: float
    """Predicted perceptual distance, 0..1, on the scale people rated pairs on."""

    more_distant_share: float
    """Share of the pairs people actually rated that they found *more* different than
    this distance: 0.8 reads "closer than 80% of the pairs people compared"."""

    typical_error: float
    """Root-mean-square error on studies held out from fitting (journal E-027)."""

    model_name: str

    @property
    def identical(self) -> bool:
        """Both mixtures count the same molecules. The fitted line knows no pair like
        that (people never rated a mixture against itself) and would still answer
        about 0.4; the honest answer is "the same", not a number."""

        def counted(side: tuple[MixtureComponent, ...]) -> set[str]:
            return {c.molecule.model_smiles for c in side if c.counted and c.molecule}

        return counted(self.first) == counted(self.second)


__all__ = ["MixtureComparison", "MixtureComponent"]
