"""Tests of :mod:`tastet.metrics.coverage`."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tastet.metrics.coverage import (
    coverage_curve,
    energy_fill_distance,
    fill_distance,
    separation_distance,
)
from tastet.selection import kernel_to_distance, select_additional, select_structures

Cloud = tuple[np.ndarray, np.ndarray, np.ndarray]


@pytest.fixture
def rng() -> np.random.Generator:
    """Seeded random generator."""
    return np.random.default_rng(0)


@pytest.fixture
def line() -> np.ndarray:
    """Distances between five points at 0, 1, 3, 6 and 10 on a line."""
    x = np.array([0.0, 1.0, 3.0, 6.0, 10.0])
    return np.abs(x[:, None] - x[None, :])


@pytest.fixture
def cloud(rng: np.random.Generator) -> Cloud:
    """Random points in 3-D: distances, energies and a selection order."""
    points = rng.normal(size=(40, 3))
    distances = np.linalg.norm(points[:, None] - points[None, :], axis=-1)
    energies = rng.normal(size=40)
    order = rng.permutation(40)[:12]
    return distances, energies, order


def unit_kernel(rng: np.random.Generator, n: int) -> np.ndarray:
    """Normalized linear kernel of *n* random unit vectors, exactly symmetric."""
    x = rng.normal(size=(n, 8))
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    K = x @ x.T
    return (K + K.T) / 2


# ── The three metrics ────────────────────────────────────────────────


def test_fill_distance_on_a_line(line: np.ndarray) -> None:
    # From the picks at 0 and 10, point 6 is the farthest: 4 from point 10.
    assert fill_distance(line, [0, 4]) == 4.0


def test_fill_distance_is_zero_when_all_are_selected(line: np.ndarray) -> None:
    assert fill_distance(line, range(5)) == 0.0


def test_fill_distance_over_a_pool(line: np.ndarray) -> None:
    # Only points 0, 1 and 3 are candidates; point 3 is 3 from the pick at 0.
    assert fill_distance(line, [0], idx_pool=[0, 1, 2]) == 3.0


def test_separation_distance_on_a_line(line: np.ndarray) -> None:
    # Picks at 0, 3 and 10: the closest two are 0 and 3.
    assert separation_distance(line, [0, 2, 4]) == 3.0


def test_separation_distance_of_one_structure_is_nan(line: np.ndarray) -> None:
    assert np.isnan(separation_distance(line, [2]))


@pytest.mark.parametrize("zero", [0.0, 1234.5])
def test_energy_fill_distance(zero: float) -> None:
    energies = np.array([0.0, 0.5, 2.0, 2.2, 7.0]) - zero
    # Picks at 0.0 and 2.2: 7.0 is the farthest, 4.8 above 2.2, whatever the zero.
    assert energy_fill_distance(energies, [0, 3]) == pytest.approx(4.8)


def test_energy_fill_distance_is_the_fill_distance_along_energy(cloud: Cloud) -> None:
    _, energies, order = cloud
    along_energy = np.abs(energies[:, None] - energies[None, :])
    assert energy_fill_distance(energies, order) == fill_distance(along_energy, order)


def test_energy_fill_distance_needs_energies_in_the_pool_only() -> None:
    energies = np.array([0.0, 1.0, 3.0, np.nan])
    assert energy_fill_distance(energies, [0], idx_pool=[0, 1, 2]) == 3.0


# ── The curve ────────────────────────────────────────────────────────


def test_curve_equals_the_metrics_of_each_prefix(cloud: Cloud) -> None:
    distances, energies, order = cloud
    pool = np.arange(5, 40)
    picks = order[np.isin(order, pool)]
    curve = coverage_curve(distances, picks, idx_pool=pool, energies=energies)
    for n in range(1, picks.size + 1):
        first = picks[:n]
        assert curve.n_selected[n - 1] == n
        assert curve.fill_distance[n - 1] == fill_distance(
            distances, first, idx_pool=pool
        )
        assert curve.energy_fill_distance[n - 1] == energy_fill_distance(
            energies, first, idx_pool=pool
        )
        np.testing.assert_equal(
            curve.separation_distance[n - 1], separation_distance(distances, first)
        )


@pytest.mark.parametrize("energy_max", [None, 0.0])
def test_fps_separation_equals_the_previous_fill_distance(
    rng: np.random.Generator, energy_max: float | None
) -> None:
    K = unit_kernel(rng, 60)
    meta = pd.DataFrame({"configuration_id": range(1, 61), "E": rng.normal(size=60)})
    _, idx_pool, selected_indices = select_structures(
        K, meta, k=10, method="fps", energy_max=energy_max, energy_col="E"
    )
    curve = coverage_curve(kernel_to_distance(K), selected_indices, idx_pool=idx_pool)
    np.testing.assert_allclose(
        curve.separation_distance[1:], curve.fill_distance[:-1], rtol=1e-12
    )


def test_extended_selection_is_measured_over_the_first_pool(
    rng: np.random.Generator,
) -> None:
    K = unit_kernel(rng, 60)
    meta = pd.DataFrame({"configuration_id": range(1, 61)})
    _, idx_pool, first = select_structures(K, meta, k=10, method="fps")
    _, later_pool, new = select_additional(K, meta, preselected_indices=first, k=5)
    distances, picks = kernel_to_distance(K), np.concatenate([first, new])
    curve = coverage_curve(distances, picks, idx_pool=idx_pool)
    np.testing.assert_allclose(
        curve.separation_distance[1:], curve.fill_distance[:-1], rtol=1e-12
    )
    with pytest.raises(ValueError, match="idx_pool"):
        coverage_curve(distances, picks, idx_pool=later_pool)


def test_curve_without_energies(cloud: Cloud) -> None:
    distances, _, order = cloud
    curve = coverage_curve(distances, order)
    assert curve.energy_fill_distance is None
    assert np.isnan(curve.separation_distance[0])
    assert list(curve.to_dataframe().columns) == [
        "n_selected",
        "fill_distance",
        "separation_distance",
    ]


def test_curve_dataframe_with_energies(cloud: Cloud) -> None:
    distances, energies, order = cloud
    table = coverage_curve(distances, order, energies=energies).to_dataframe()
    assert len(table) == order.size
    assert table.columns[-1] == "energy_fill_distance"


# ── Errors ───────────────────────────────────────────────────────────


def test_no_selected_structure_is_an_error(line: np.ndarray) -> None:
    with pytest.raises(ValueError, match="empty"):
        fill_distance(line, [])


def test_a_selected_structure_outside_the_pool_is_an_error(line: np.ndarray) -> None:
    with pytest.raises(ValueError, match="idx_pool"):
        fill_distance(line, [4], idx_pool=[0, 1, 2])


def test_an_index_out_of_range_is_an_error(line: np.ndarray) -> None:
    with pytest.raises(ValueError, match="row indices"):
        separation_distance(line, [0, 5])
    with pytest.raises(ValueError, match="row indices"):
        fill_distance(line, [-1, 2])


def test_two_dimensional_indices_are_an_error(line: np.ndarray) -> None:
    with pytest.raises(ValueError, match="one-dimensional"):
        coverage_curve(line, [[0, 1]])


def test_a_boolean_mask_is_an_error(line: np.ndarray) -> None:
    with pytest.raises(TypeError, match="integer"):
        fill_distance(line, np.array([True, False, True, False, False]))


def test_a_non_square_matrix_is_an_error(line: np.ndarray) -> None:
    with pytest.raises(ValueError, match="square"):
        fill_distance(line[:3], [0])


def test_a_missing_energy_in_the_pool_is_an_error(line: np.ndarray) -> None:
    energies = np.array([0.0, 1.0, np.nan, 3.0, 4.0])
    with pytest.raises(ValueError, match="missing for 1 of 5"):
        energy_fill_distance(energies, [0])
    with pytest.raises(ValueError, match="missing for 1 of 5"):
        coverage_curve(line, [0, 1], energies=energies)


def test_energies_of_the_wrong_length_are_an_error(line: np.ndarray) -> None:
    with pytest.raises(ValueError, match="shape"):
        coverage_curve(line, [0, 1], energies=np.zeros(4))
