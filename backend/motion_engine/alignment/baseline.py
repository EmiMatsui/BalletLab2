"""The same alignment written as plainly as possible, to check the fast version against.

It keeps the whole table in memory and visits one pair at a time, so use it for
short recordings only.
"""

import math

import numpy as np

from motion_engine.alignment.dtw import (
    Alignment,
    AlignmentSettings,
    Failure,
    Performance,
    prepare,
)


def pair_cost(a: list[float], b: list[float], min_shared: float) -> float:
    squares = [
        (x - y) ** 2 for x, y in zip(a, b, strict=True) if not math.isnan(x) and not math.isnan(y)
    ]
    if not squares or len(squares) < min_shared * len(a) - 1e-9:
        return math.inf
    return math.sqrt(sum(squares) / len(squares))


def full_dtw(
    a: Performance, b: Performance, settings: AlignmentSettings | None = None
) -> Alignment:
    settings = settings or AlignmentSettings(window=None)
    left, right = prepare(a, settings.min_shared), prepare(b, settings.min_shared)
    used = left.count / max(1, len(a.values)), right.count / max(1, len(b.values))
    rows, columns = left.count, right.count
    if min(rows, columns) < 2:
        return Alignment(None, None, None, *used, 0, Failure.NOT_ENOUGH_DATA)

    values_a, values_b = left.values.tolist(), right.values.tolist()
    table = np.full((rows, columns), math.inf)
    came_from: dict[tuple[int, int], tuple[int, int]] = {}
    cells = 0
    for i in range(rows):
        for j in range(columns):
            apart = left.relative_time[i] - right.relative_time[j]
            if settings.window is not None and abs(apart) > settings.window:
                continue
            cells += 1
            cost = pair_cost(values_a[i], values_b[j], settings.min_shared)
            if i == j == 0:
                table[0, 0] = 2 * cost
                continue
            options = [
                (table[p, q] + weight * cost, order, (p, q))
                for order, (p, q, weight) in enumerate(
                    [(i - 1, j - 1, 2), (i - 1, j, 1), (i, j - 1, 1)]
                )
                if p >= 0 and q >= 0
            ]
            table[i, j], _, came_from[i, j] = min(options)

    total = float(table[-1, -1])
    if math.isinf(total):
        return Alignment(None, None, None, *used, cells, Failure.NO_PATH)
    path = [(rows - 1, columns - 1)]
    while path[-1] != (0, 0):
        path.append(came_from[path[-1]])
    path.reverse()
    pairs = np.array([(left.frames[i], right.frames[j]) for i, j in path], dtype=np.int64)
    both = [left.valid[i] & right.valid[j] for i, j in path]
    return Alignment(total / (rows + columns), pairs, float(np.mean(both)), *used, cells)
