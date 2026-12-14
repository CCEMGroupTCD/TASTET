r"""Coverage and redundancy of a selection.

:func:`fill_distance` measures how completely the selected structures cover
the candidate ensemble, :func:`separation_distance` how redundant they are,
and :func:`energy_fill_distance` the coverage along the energy axis.
:func:`coverage_curve` gives the three after each selected structure.
Fig. 2 of the `TASTET paper <https://doi.org/10.26434/chemrxiv.15008498/v1>`_
illustrates them, and the tutorial :doc:`/tutorials/coverage` applies them to a
toy ensemble.

The fill and separation distances use the kernel-induced distance of
:func:`tastet.selection.kernel_to_distance`, which for a normalized kernel is

.. math::

    d(A, B) = \sqrt{2 \left(1 - K(A, B)\right)},

from 0 for identical representations to :math:`\sqrt{2}` for structures with
zero kernel similarity.

Example::

    from tastet.metrics.coverage import coverage_curve
    from tastet.selection import kernel_to_distance, select_structures

    selected, idx_pool, selected_indices = select_structures(
        K, meta, k=30, method="fps"
    )
    curve = coverage_curve(kernel_to_distance(K), selected_indices, idx_pool=idx_pool)
    curve.fill_distance[-1]  # the fill distance of all 30 selected structures
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CoverageCurve:
    """Fill, separation and energy fill distances after each selected structure.

    Element ``n - 1`` of every array describes the first ``n`` selected
    structures.

    :ivar n_selected: Number of selected structures, from 1 to *k*.
    :vartype n_selected: ndarray, shape (k,)
    :ivar fill_distance: Fill distance.
    :vartype fill_distance: ndarray, shape (k,)
    :ivar separation_distance: Separation distance; ``nan`` for one structure.
    :vartype separation_distance: ndarray, shape (k,)
    :ivar energy_fill_distance: Energy fill distance; *None* without energies.
    :vartype energy_fill_distance: ndarray, shape (k,), or None
    """

    n_selected: np.ndarray
    fill_distance: np.ndarray
    separation_distance: np.ndarray
    energy_fill_distance: np.ndarray | None = None

    def to_dataframe(self) -> pd.DataFrame:
        """Tabulate the curve, one row per number of selected structures.

        :returns: One column per curve; ``energy_fill_distance`` only when
            energies were given.
        """
        return pd.DataFrame({k: v for k, v in asdict(self).items() if v is not None})


def _square(distances: np.ndarray) -> np.ndarray:
    """Return *distances* as an array, checked to be a square matrix."""
    D = np.asarray(distances)
    if D.ndim != 2 or D.shape[0] != D.shape[1]:
        raise ValueError(f"distances must be a square matrix, got shape {D.shape}.")
    return D


def _rows(indices: np.ndarray | list, name: str, n: int) -> np.ndarray:
    """Return *indices* as an array, checked to be row indices of ``n`` structures."""
    idx = np.asarray(indices)
    if idx.size == 0:
        raise ValueError(f"{name} is empty.")
    if idx.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {idx.shape}.")
    if idx.dtype.kind not in "iu":
        raise TypeError(f"{name} must hold integer row indices, got {idx.dtype}.")
    if idx.min() < 0 or idx.max() >= n:
        raise ValueError(f"{name} must hold row indices in [0, {n}).")
    return idx


def _selection(
    selected_indices: np.ndarray | list, idx_pool: np.ndarray | list | None, n: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the checked rows of the selection and of the candidate ensemble."""
    idx = _rows(selected_indices, "selected_indices", n)
    if idx_pool is None:
        return idx, np.arange(n)
    rows = _rows(idx_pool, "idx_pool", n)
    if not np.isin(idx, rows).all():
        raise ValueError("Every selected structure must belong to idx_pool.")
    return idx, rows


def _pool_energies(energies: np.ndarray, rows: np.ndarray, n: int) -> np.ndarray:
    """Return *energies* as a float array, checked to cover the candidate ensemble."""
    e = np.asarray(energies, dtype=float)
    if e.shape != (n,):
        raise ValueError(f"energies must have shape ({n},), got {e.shape}.")
    missing = int((~np.isfinite(e[rows])).sum())
    if missing:
        raise ValueError(
            "The energy fill distance needs the energy of every structure of "
            f"the candidate ensemble; missing for {missing} of {rows.size}."
        )
    return e


def fill_distance(
    distances: np.ndarray,
    selected_indices: np.ndarray | list,
    *,
    idx_pool: np.ndarray | list | None = None,
) -> float:
    """Largest distance between a candidate structure and its nearest selected one.

    Every structure of the candidate ensemble has a selected structure within
    this distance, so lower values mean more complete coverage.

    :param distances: Pairwise distance matrix, shape ``(N, N)``, e.g. from
        :func:`tastet.selection.kernel_to_distance`.
    :param selected_indices: Row indices of the selected structures.
    :param idx_pool: Row indices of the candidate ensemble, e.g. the
        ``idx_pool`` returned by :func:`tastet.selection.select_structures`.
        *None* = all ``N`` structures.
    :returns: The fill distance, in the unit of *distances*.
    :raises ValueError: If no structure is selected, *distances* is not
        square, an index is out of range, or a selected structure is not in
        *idx_pool*.
    :raises TypeError: If the indices are not integers.
    """
    D = _square(distances)
    idx, rows = _selection(selected_indices, idx_pool, D.shape[0])
    return float(D[np.ix_(rows, idx)].min(axis=1).max())


def separation_distance(
    distances: np.ndarray, selected_indices: np.ndarray | list
) -> float:
    """Smallest distance between two selected structures.

    Values near zero mean that the selection holds nearly identical
    structures.

    :param distances: Pairwise distance matrix, shape ``(N, N)``, e.g. from
        :func:`tastet.selection.kernel_to_distance`.
    :param selected_indices: Row indices of the selected structures.
    :returns: The separation distance, in the unit of *distances*; ``nan``
        for a single selected structure.
    :raises ValueError: If no structure is selected, *distances* is not
        square, or an index is out of range.
    :raises TypeError: If the indices are not integers.
    """
    D = _square(distances)
    idx = _rows(selected_indices, "selected_indices", D.shape[0])
    if idx.size == 1:
        return float("nan")
    return float(D[np.ix_(idx, idx)][np.triu_indices(idx.size, k=1)].min())


def energy_fill_distance(
    energies: np.ndarray,
    selected_indices: np.ndarray | list,
    *,
    idx_pool: np.ndarray | list | None = None,
) -> float:
    """Fill distance along the energy axis.

    The largest energy difference between a structure of the candidate
    ensemble and the selected structure closest to it in energy. It needs the
    energy of every candidate at the target level of theory, so it applies to
    benchmark ensembles in which every structure was computed at that level.
    Absolute and relative energies give the same value.

    :param energies: Energy of every structure, shape ``(N,)``, in the row
        order of the kernel. Structures outside *idx_pool* may be ``nan``.
    :param selected_indices: Row indices of the selected structures.
    :param idx_pool: Row indices of the candidate ensemble. *None* = all
        ``N`` structures.
    :returns: The energy fill distance, in the unit of *energies*.
    :raises ValueError: If no structure is selected, *energies* is not
        one-dimensional, an index is out of range, a selected structure is
        not in *idx_pool*, or a candidate has no energy.
    :raises TypeError: If the indices are not integers.
    """
    n = np.size(energies)
    idx, rows = _selection(selected_indices, idx_pool, n)
    e = _pool_energies(energies, rows, n)
    return float(np.abs(e[rows, None] - e[idx]).min(axis=1).max())


def coverage_curve(
    distances: np.ndarray,
    selected_indices: np.ndarray | list,
    *,
    idx_pool: np.ndarray | list | None = None,
    energies: np.ndarray | None = None,
) -> CoverageCurve:
    """Fill, separation and energy fill distances after each selected structure.

    Element ``n - 1`` of each curve is the metric of the first ``n`` structures
    of *selected_indices*. This suits farthest point sampling: with a fixed
    seed, its first ``n`` picks are its selection for a budget of ``n``, and
    its separation distance at ``n`` equals its fill distance at ``n - 1``.
    k-medoids selections are not nested: select at each budget and evaluate
    each selection with :func:`fill_distance`, :func:`separation_distance`
    and :func:`energy_fill_distance`.

    For a selection extended with :func:`tastet.selection.select_additional`,
    pass the earlier indices followed by the new ones, and the ``idx_pool`` of
    the first selection (the one ``select_additional`` returns leaves out the
    earlier picks).

    :param distances: Pairwise distance matrix, shape ``(N, N)``, e.g. from
        :func:`tastet.selection.kernel_to_distance`.
    :param selected_indices: Row indices of the selected structures, in
        selection order.
    :param idx_pool: Row indices of the candidate ensemble. *None* = all
        ``N`` structures.
    :param energies: Energy of every structure, shape ``(N,)``, for the
        energy fill distance (see :func:`energy_fill_distance`). *None* =
        leave it out.
    :returns: The three metrics after each selected structure.
    :raises ValueError: If no structure is selected, *distances* is not
        square, an index is out of range, a selected structure is not in
        *idx_pool*, or a candidate has no energy.
    :raises TypeError: If the indices are not integers.
    """
    D = _square(distances)
    n = D.shape[0]
    idx, rows = _selection(selected_indices, idx_pool, n)
    k = idx.size

    fill = np.empty(k)
    separation = np.full(k, np.nan)
    nearest = np.full(rows.size, np.inf)
    closest = np.inf
    for i, pick in enumerate(idx):
        np.minimum(nearest, D[rows, pick], out=nearest)
        fill[i] = nearest.max()
        if i:
            closest = min(closest, D[idx[:i], pick].min())
            separation[i] = closest

    energy_fill = None
    if energies is not None:
        e = _pool_energies(energies, rows, n)
        energy_fill = np.empty(k)
        nearest = np.full(rows.size, np.inf)
        for i, pick in enumerate(idx):
            np.minimum(nearest, np.abs(e[rows] - e[pick]), out=nearest)
            energy_fill[i] = nearest.max()

    return CoverageCurve(np.arange(1, k + 1), fill, separation, energy_fill)
