"""Leave-one-patient-out folds shared by the annotation and deconvolution tasks.

Holding out whole patients keeps P7's two samples (s7, s8) together and keeps
each bulk replicate in the same fold as its single-cell sample.
"""

from dataclasses import dataclass

import numpy as np

from codebase.features.io import SingleCellData


@dataclass(frozen=True)
class Fold:
    name: str
    val_patients: tuple[str, ...]

    def val_cells(self, sc: SingleCellData) -> np.ndarray:
        return np.isin(sc.patients, self.val_patients)


def leave_one_patient_out(sc: SingleCellData) -> list[Fold]:
    return [Fold(name=patient, val_patients=(patient,)) for patient in sorted(set(sc.patients))]
