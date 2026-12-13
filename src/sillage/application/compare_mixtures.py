"""Two lists of molecules in, how differently people would find they smell out.

Every line is read exactly as a single prediction reads it (``PredictOdor.read``):
the same names, the same SMILES, the same refusals. A refused line stays in the
answer, marked, and is left out of its mixture's average -- the person sees what was
compared. Only a mixture with nothing left is refused as a whole.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from sillage.application.predict_odor import PredictOdor
from sillage.domain import (
    MixtureComparison,
    MixtureComponent,
    Refusal,
    RefusalReason,
)
from sillage.domain.ports import MixtureSpace

MAX_COMPONENTS = 50
"""Per mixture. The largest mixture people rated in the DREAM data has 43 molecules;
the limit keeps a public endpoint from being handed thousands of lines to resolve."""


@dataclass(frozen=True, slots=True)
class CompareMixtures:
    predict: PredictOdor
    space: MixtureSpace

    def __call__(self, first: Sequence[str], second: Sequence[str]) -> MixtureComparison | Refusal:
        sides = []
        for label, lines in (("first", first), ("second", second)):
            lines = [line for line in lines if line.strip()]
            if not lines:
                return Refusal(RefusalReason.INVALID_INPUT, f"the {label} mixture is empty")
            if len(lines) > MAX_COMPONENTS:
                detail = f"the {label} mixture has {len(lines)} molecules"
                return Refusal(
                    RefusalReason.INVALID_INPUT, f"{detail}, the limit is {MAX_COMPONENTS}"
                )
            components = self._read(lines)
            if not any(c.counted for c in components):
                return Refusal(
                    RefusalReason.NO_USABLE_MOLECULE,
                    f"no molecule of the {label} mixture is one the model answers for",
                )
            sides.append(components)

        embed = self.predict.predictor.embed
        first_c, second_c = sides
        distance = self.space.distance(
            [embed(c.molecule) for c in first_c if c.counted],
            [embed(c.molecule) for c in second_c if c.counted],
        )
        return MixtureComparison(
            first=first_c,
            second=second_c,
            distance=distance,
            more_distant_share=self.space.more_distant_share(distance),
            typical_error=self.space.typical_error,
            model_name=self.predict.predictor.name,
        )

    def _read(self, lines: Sequence[str]) -> tuple[MixtureComponent, ...]:
        seen: set[str] = set()
        components = []
        for line in lines:
            resolved = self.predict.read(line)
            if isinstance(resolved, Refusal):
                components.append(MixtureComponent(query=line.strip(), refusal=resolved))
                continue
            # Same structure typed twice (a name and its SMILES): one molecule, counted once.
            key = resolved.molecule.model_smiles
            components.append(
                MixtureComponent(
                    query=line.strip(),
                    molecule=resolved.molecule,
                    names=resolved.names,
                    repeated=key in seen,
                )
            )
            seen.add(key)
        return tuple(components)


__all__ = ["MAX_COMPONENTS", "CompareMixtures"]
