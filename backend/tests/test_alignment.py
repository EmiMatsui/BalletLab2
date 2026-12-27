import itertools
import math

import numpy as np
import pytest

from motion_engine.alignment.baseline import full_dtw, pair_cost
from motion_engine.alignment.dtw import (
    Alignment,
    AlignmentSettings,
    Array,
    Failure,
    Performance,
    align,
)

NAN = float("nan")
ANY = AlignmentSettings(window=None)


def perform(values: object, times: object = None) -> Performance:
    array = np.array(values, dtype=float)
    if array.ndim == 1:
        array = array[:, np.newaxis]
    stamps = np.arange(len(array)) * 40.0 if times is None else np.array(times, dtype=float)
    return Performance(array, stamps)


def pairs(result: Alignment) -> list[tuple[int, int]]:
    assert result.path is not None
    return [(int(i), int(j)) for i, j in result.path]


def both(a: Performance, b: Performance, settings: AlignmentSettings = ANY) -> Alignment:
    """Run both versions and insist that they agree."""
    fast, plain = align(a, b, settings), full_dtw(a, b, settings)
    assert (fast.failure, fast.cells) == (plain.failure, plain.cells)
    assert (fast.used_a, fast.used_b) == (plain.used_a, plain.used_b)
    score = align(a, b, settings, with_path=False)
    assert (score.distance, score.failure, score.path) == (fast.distance, fast.failure, None)
    if fast.distance is None:
        assert fast.path is None and plain.path is None
    else:
        assert fast.distance == pytest.approx(plain.distance, rel=1e-12, abs=1e-12)
        assert pairs(fast) == pairs(plain)
        assert fast.shared == plain.shared
    return fast


# Answers worked out by hand


def test_the_same_performance_matches_itself() -> None:
    result = both(perform([1, 2, 4, 3]), perform([1, 2, 4, 3]))
    assert result.distance == 0
    assert pairs(result) == [(0, 0), (1, 1), (2, 2), (3, 3)]


def test_a_slower_copy_matches_without_difference() -> None:
    result = both(perform([1, 5, 9]), perform([1, 1, 5, 5, 9, 9]))
    assert result.distance == 0
    assert pairs(result) == [(0, 0), (0, 1), (1, 2), (1, 3), (2, 4), (2, 5)]


def test_a_small_table() -> None:
    """Costs for [0, 2] and [0, 1, 2]:   0 1 2
                                         2 1 0
    Best: (0,0) free, then (0,1) or (1,1) at cost 1, then (1,2) free. 1 over 5 frames."""
    result = both(perform([0, 2]), perform([0, 1, 2]))
    assert result.distance == pytest.approx(1 / 5)


def test_a_constant_difference_is_the_distance() -> None:
    a = np.array([[0.0, 0], [10, 20], [30, 0], [5, 5]])
    assert both(perform(a), perform(a + 3)).distance == pytest.approx(3)


def test_difference_uses_only_shared_measurements() -> None:
    assert pair_cost([1, NAN, 3, 4], [1, 9, NAN, 7], 0.5) == pytest.approx(math.sqrt(9 / 2))
    assert pair_cost([1, NAN, 3, NAN], [1, 9, NAN, 7], 0.5) == math.inf


def every_path(rows: int, columns: int) -> list[list[tuple[int, int]]]:
    if (rows, columns) == (1, 1):
        return [[(0, 0)]]
    options = [(rows - 1, columns - 1), (rows - 1, columns), (rows, columns - 1)]
    return [
        [*path, (rows - 1, columns - 1)] for r, c in options if r and c for path in every_path(r, c)
    ]


def test_no_other_path_is_better() -> None:
    random = np.random.default_rng(1)
    for rows, columns in itertools.product(range(2, 6), repeat=2):
        a, b = random.normal(size=(rows, 2)), random.normal(size=(columns, 2))
        result = both(perform(a), perform(b))
        totals = []
        for path in every_path(rows, columns):
            cost = 2 * math.dist(a[0], b[0]) / math.sqrt(2)
            for (i, j), (k, m) in itertools.pairwise(path):
                cost += (k - i + m - j) * math.dist(a[k], b[m]) / math.sqrt(2)
            totals.append(cost / (rows + columns))
        assert result.distance == pytest.approx(min(totals))


# The fast version against the plain one


def random_performance(random: np.random.Generator, missing: float) -> Performance:
    frames = int(random.integers(2, 30))
    values = random.normal(size=(frames, 4)).cumsum(axis=0)
    values[random.random(values.shape) < missing] = NAN
    return perform(values, np.cumsum(random.uniform(5, 100, frames)))


@pytest.mark.parametrize("window", [None, 0.05, 0.2, 1])
@pytest.mark.parametrize("missing", [0, 0.1, 0.4])
def test_fast_and_plain_versions_agree(window: float | None, missing: float) -> None:
    random = np.random.default_rng(7)
    settings = AlignmentSettings(window=window)
    outcomes = [
        both(random_performance(random, missing), random_performance(random, missing), settings)
        for _ in range(25)
    ]
    if missing < 0.4:  # With more missing, a small window rightly leaves no path at all.
        assert any(outcome.failure is None for outcome in outcomes)


def test_a_path_is_ordered_and_complete() -> None:
    random = np.random.default_rng(3)
    a, b = random_performance(random, 0), random_performance(random, 0)
    path = align(a, b, ANY).path
    assert path is not None
    steps = np.diff(path, axis=0)
    assert set(map(tuple, steps.tolist())) <= {(0, 1), (1, 0), (1, 1)}
    assert path[0].tolist() == [0, 0]
    assert path[-1].tolist() == [len(a.values) - 1, len(b.values) - 1]


def test_order_of_the_performances_does_not_change_the_distance() -> None:
    random = np.random.default_rng(4)
    a, b = random_performance(random, 0.1), random_performance(random, 0.1)
    assert align(a, b, ANY).distance == pytest.approx(align(b, a, ANY).distance)


# Window


def test_window_uses_relative_time_not_frame_numbers() -> None:
    """Same movement and length, but one recording has most of its frames in the first half."""
    even = np.linspace(0, 1, 21)
    uneven = np.concatenate([np.linspace(0, 0.5, 31), np.linspace(0.55, 1, 10)])

    def shape(t: Array) -> Array:
        angles: Array = np.sin(3 * t) * 50
        return angles

    settings = AlignmentSettings(window=0.06)
    a, b = perform(shape(even), even * 1000), perform(shape(uneven), uneven * 3000)
    path = both(a, b, settings).path
    assert path is not None
    assert np.abs(even[path[:, 0]] - uneven[path[:, 1]]).max() <= 0.06


def test_the_window_limits_warping() -> None:
    early, late = np.zeros(50), np.zeros(50)
    early[5:10], late[35:40] = 9, 9
    assert both(perform(early), perform(late)).distance == 0
    limited = both(perform(early), perform(late), AlignmentSettings(window=0.2)).distance
    assert limited is not None and limited > 0.5


# Missing data and limits


def test_a_short_gap_is_skipped_not_filled() -> None:
    values = np.linspace(0, 90, 30)
    broken = values.copy()
    broken[10:13] = NAN
    result = both(perform(broken), perform(values), AlignmentSettings())
    assert result.path is not None
    assert not {10, 11, 12} & set(result.path[:, 0].tolist())
    assert result.used_a == pytest.approx(0.9) and result.used_b == 1
    assert result.distance is not None and result.distance < 1


def test_partly_measured_frames_lower_the_shared_part() -> None:
    a = np.ones((10, 4))
    a[:, 0] = NAN
    result = both(perform(a), perform(np.ones((10, 4))))
    assert (result.distance, result.shared) == (0, 0.75)


@pytest.mark.parametrize("values", [[], [1.0], [NAN] * 5, [NAN, 1, NAN]])
def test_too_little_data(values: list[float]) -> None:
    a = perform(np.array(values).reshape(-1, 1))
    assert both(a, perform([1, 2, 3])).failure is Failure.NOT_ENOUGH_DATA


def test_nothing_measured_in_both() -> None:
    a, b = np.ones((5, 2)), np.ones((5, 2))
    a[:, 0], b[:, 1] = NAN, NAN
    result = both(perform(a), perform(b))
    assert (result.failure, result.used_a) == (Failure.NO_PATH, 1)


def test_an_end_that_cannot_be_reached() -> None:
    """The dancer in A is visible only in the first half, so its end has no partner in time."""
    a = np.ones(40)
    a[20:] = NAN
    b = perform(np.ones(40))
    assert both(perform(a), b, AlignmentSettings(window=0.2)).failure is Failure.NO_PATH
    assert both(perform(a), b).failure is None


@pytest.mark.parametrize("window", [None, 0.2])
def test_too_large_is_refused_before_the_work(window: float | None) -> None:
    a = perform(np.ones(100))
    whole = align(a, a, AlignmentSettings(window=window))
    exact = AlignmentSettings(window=window, max_cells=whole.cells)
    assert align(a, a, exact).failure is None
    less = AlignmentSettings(window=window, max_cells=whole.cells - 1)
    result = align(a, a, less)
    assert (result.failure, result.distance, result.cells) == (
        Failure.TOO_LARGE,
        None,
        whole.cells,
    )


def test_bad_input_is_refused() -> None:
    with pytest.raises(ValueError, match="increase"):
        perform([1, 2], [0, 0])
    with pytest.raises(ValueError, match="infinite"):
        perform([1, math.inf])
    with pytest.raises(ValueError, match="same length"):
        perform([1, 2], [0])
    with pytest.raises(ValueError, match="same measurements"):
        align(perform([1, 2]), perform([[1, 2], [3, 4]]))
    for settings in ({"window": 0}, {"window": 1.5}, {"min_shared": 0}, {"max_cells": 0}):
        with pytest.raises(ValueError):
            AlignmentSettings(**settings)
