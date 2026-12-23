# Copyright (c) 2026 Down Syndrome Education International and contributors
# SPDX-License-Identifier: AGPL-3.0-or-later

"""Per-chain BFMI shared by the geometry and repeater experiments."""

from typing import Any

import numpy as np
from dse_research_utils.statistics.diagnostics import (
    bfmi_per_chain as _shared_bfmi_per_chain,
)


def bfmi_per_chain(idata: Any) -> np.ndarray:
    """Return per-chain values; stop if energy diagnostics are unavailable."""
    if "energy" not in idata.sample_stats:
        raise KeyError("energy")
    values = _shared_bfmi_per_chain(idata)
    if values is None:
        raise ValueError("Energy diagnostics cannot be read in chain and draw order")
    return np.asarray(values, dtype=float)
