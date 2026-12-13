"""What one prediction request ends in: an answer, or a refusal with a reason."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from sillage.domain.molecule import KnownMolecule, Molecule, Neighbour
from sillage.domain.names import MoleculeNames
from sillage.domain.odor import OdorProfile
from sillage.domain.odor_map import MapPosition


class RefusalReason(StrEnum):
    """Why the service declines to predict. Stable codes: the API and the metrics
    exported for drift monitoring both key on these values."""

    INVALID_INPUT = "invalid_input"
    UNKNOWN_NAME = "unknown_name"
    NAME_LOOKUP_UNAVAILABLE = "name_lookup_unavailable"
    """The name is not in the local directory and PubChem could not be reached. Not
    the user's fault, and not a statement that the name does not exist."""
    MULTIPLE_COMPONENTS = "multiple_components"
    INORGANIC = "inorganic"
    CHARGED = "charged"
    UNSEEN_ELEMENT = "unseen_element"
    WEIGHT_OUT_OF_RANGE = "weight_out_of_range"
    NO_USABLE_MOLECULE = "no_usable_molecule"
    """A mixture to compare has no molecule left the model answers for."""


@dataclass(frozen=True, slots=True)
class Refusal:
    """A declined request. Not an error: refusing is a designed answer.

    Outside the declared scope the model is about six times more likely to fail
    catastrophically, and on an unseen element it makes seventeen times more
    confident claims (journal E-008, E-010). Saying "this is outside what I was
    built for" is the correct output for those inputs.
    """

    reason: RefusalReason
    detail: str
    molecule: Molecule | None = None
    """Present when the input parsed but fell outside the scope."""


class Caveat(StrEnum):
    """Something true about this particular answer that the user must be told."""

    STEREO_DISCARDED = "stereo_discarded"
    """The input specified stereochemistry; the model cannot see it."""

    STEREO_UNRELIABLE = "stereo_unreliable"
    """The input specified stereochemistry and the model used it -- but on pairs of
    isomers it ranks a note no better than a second expert collection does, which is
    barely above a coin: the training data's isomer descriptions disagree (E-020)."""


@dataclass(frozen=True, slots=True)
class OdorReport:
    """A successful prediction, with everything needed to read it honestly."""

    molecule: Molecule
    profile: OdorProfile
    neighbours: tuple[Neighbour, ...]
    known: KnownMolecule | None
    """What the dataset says when this exact molecule is in it, otherwise None.

    Shown next to the prediction, never instead of it. For a known molecule the
    useful answer is both: what experts recorded, and whether the model agrees."""

    caveats: tuple[Caveat, ...]
    model_name: str
    names: MoleculeNames | None = None
    query_kind: str = "smiles"
    """``name`` when the user typed a name, ``smiles`` when a structure."""

    matched_name: str | None = None
    """The name the input matched, as the directory spells it, when it was a name."""

    map_position: MapPosition | None = None
    """Where the molecule lands on the odour map, when the model ships with one."""
