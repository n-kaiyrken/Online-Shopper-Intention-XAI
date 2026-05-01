"""Resampler zoo per thesis Section 5.A.

Each entry returns a *fresh* resampler (not a shared instance) so the same
factory can be safely reused across the 10 CV folds.

CTGAN-based oversampling (Section 5.A bonus) requires the optional ``ctgan``
package and is intentionally NOT included here yet — it will be added when
the Phase-2.A CTGAN comparison run is scheduled.
"""
from __future__ import annotations

from typing import Callable

from imblearn.combine import SMOTEENN, SMOTETomek
from imblearn.over_sampling import (
    ADASYN,
    SMOTE,
    BorderlineSMOTE,
    SVMSMOTE,
)

SEED = 42

ResamplerFactory = Callable[[], object | None]

RESAMPLERS: dict[str, ResamplerFactory] = {
    "none":        lambda: None,
    "smote":       lambda: SMOTE(k_neighbors=5, random_state=SEED),
    "adasyn":      lambda: ADASYN(random_state=SEED),
    "bsmote1":     lambda: BorderlineSMOTE(kind="borderline-1", random_state=SEED),
    "bsmote2":     lambda: BorderlineSMOTE(kind="borderline-2", random_state=SEED),
    "svmsmote":    lambda: SVMSMOTE(random_state=SEED),
    "smote_enn":   lambda: SMOTEENN(random_state=SEED),
    "smote_tomek": lambda: SMOTETomek(random_state=SEED),
}


def make_resampler(name: str):
    if name not in RESAMPLERS:
        raise KeyError(f"unknown resampler {name!r}; known: {list(RESAMPLERS)}")
    return RESAMPLERS[name]()
