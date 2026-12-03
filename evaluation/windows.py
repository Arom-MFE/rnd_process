"""How much the outcome windows of a group's rows overlap, and which rows can be kept so that none overlap."""
import numbers

import numpy as np


def _check(session_index, distance) -> np.ndarray:
    """session_index as an int array; raise unless it rises strictly and distance is an int of at least 1."""
    if isinstance(distance, bool) or not isinstance(distance, numbers.Integral) or distance < 1:
        raise ValueError(f"distance must be an int of at least 1, got {distance!r}")
    index = np.asarray(session_index, dtype=np.int64)
    if index.ndim != 1 or index.size == 0:
        raise ValueError(f"session_index must be a non-empty one-dimensional array, got shape {index.shape}")
    if (np.diff(index) <= 0).any():
        raise ValueError("session_index must rise strictly: rows must be sorted and no session may repeat")
    return index


def overlap_numbers(session_index, distance) -> dict:
    """rows, overlap, effective_rows and width_degrees of rows whose windows run distance sessions after each index."""
    index = _check(session_index, distance)
    rows = index.size
    # rho = share of two windows that is shared; a row shares all of its own window
    gap = np.abs(index[:, None] - index[None, :]).astype(float)
    rho = np.maximum(0.0, 1.0 - gap / distance)
    row_sums = rho.sum(axis=1)
    overlap = row_sums.sum() / rows
    # width_degrees = trace(MR)^2 / trace(MRMR), M the centring matrix
    trace_of_square = (rho**2).sum() - (2 / rows) * (row_sums**2).sum() + overlap**2
    width_degrees = (rows - overlap) ** 2 / trace_of_square if trace_of_square > 0 else np.nan
    return {"rows": rows, "overlap": overlap, "effective_rows": rows / overlap, "width_degrees": width_degrees}


def non_overlapping(session_index, distance, start: int) -> np.ndarray:
    """Positions kept from start on, each at least distance sessions after the last kept one."""
    index = _check(session_index, distance)
    if isinstance(start, bool) or not isinstance(start, numbers.Integral) or not 0 <= start < index.size:
        raise ValueError(f"start must be a position from 0 to {index.size - 1}, got {start!r}")
    kept = [int(start)]
    while True:
        # the first row at or after the last kept index plus distance
        following = int(np.searchsorted(index, index[kept[-1]] + distance, side="left"))
        if following >= index.size:
            return np.array(kept, dtype=np.int64)
        kept.append(following)


def start_positions(session_index, distance) -> np.ndarray:
    """Every position whose index lies below the first index plus distance; position 0 is the first start."""
    index = _check(session_index, distance)
    return np.flatnonzero(index < index[0] + distance)
