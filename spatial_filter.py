# -*- coding: utf-8 -*-
"""Spatial post-filter of the class map, one camera line at a time (``simulation.json`` ``spatial_filter``).

A pixel classifier decides every pixel on its own, so noise appears as isolated wrong pixels
inside an object. This filter replaces each object pixel's class with the decision of a square
``k x k`` window around it: ``k`` pixels along the slit and ``k`` camera lines along the scan.

* ``majority`` - the most frequent object class in the window (the class ids only).
* ``soft`` - the class with the largest summed probability in the window (needs the model's
  per-pixel class probabilities; a line whose window lacks them is decided by ``majority``).

Pixels whose id is *fixed* (the model's background classes, the object-mask cut id, invalid
pixels, any id that is not one of the model's classes) keep their id and do not vote: an object
neither grows into the belt nor erodes, only the material inside it is smoothed.

The window needs ``r = (k - 1) // 2`` lines after the centre one, so line ``n`` is decided when
line ``n + r`` arrives: the filter delays every line by ``r`` camera lines (``delay_lines``).
The ejector that acts on a decision schedules it by the line's own index (``LineDecision.line``),
so the delay only uses up part of the camera-to-valve time budget.

Window edges are truncated, not padded: only pixels that exist vote (the slit ends, before the
first line, lost lines, and the last lines at a flush).

Measured offline on the labelled cubes of Kratom_231169 (report_spatial_filters_2026-12-11.png):
+0.9 to +2.3 points of balanced accuracy for the good models; nothing can fix a systematic error.
"""
from __future__ import annotations

from collections import deque
from typing import Any, NamedTuple

import numpy as np
from numba import njit

MODES = ('off', 'majority', 'soft')
SIZES = (3, 5, 7)
FIXED_IDS = (254, 255)           # the object-mask cut id without a background class, invalid pixels


class LineDecision(NamedTuple):
    """One filtered line, as handed to a line listener (an ejector controller, a recorder)."""
    line: int                    # true sensor line index (lost lines included): schedule on this
    seq: int                     # delivered line number
    t_sensor: float              # time.perf_counter() when the camera delivered the line
    t_emit: float                # when the filter released it (decision ready)
    delay_lines: int             # lines the filter held it back (r = (k - 1) // 2; 0 when off)
    delay_ms: float              # delay_lines at the current line rate
    mode: str                    # mode used for this line: 'off', 'majority' or 'soft'
    size: int                    # window size k
    model_generation: int
    edge: bool                   # the window missed lines (start, lost lines, flush)
    ids: np.ndarray              # (slit,) uint8 class ids after the filter (a copy)


# ------------------------------------------------------------------ kernels
@njit(cache=True, nogil=True)
def majority_line(window, centre, r, n_classes):  # pragma: no cover - compiled
    """Majority of ``window`` ``(rows, slit)`` int16 compact class indices (-1 = does not vote)
    over ``2r+1`` columns around each pixel, for the pixels of ``centre`` ``(slit,)`` that vote.

    Tie: the centre pixel's own class when it is among the most frequent, else the lowest index.
    Returns ``(slit,)`` int16, -1 where the centre pixel does not vote."""
    rows, slit = window.shape
    column = np.zeros((slit, n_classes), np.int32)
    for y in range(rows):
        for x in range(slit):
            c = window[y, x]
            if c >= 0:
                column[x, c] += 1
    acc = np.zeros(n_classes, np.int32)
    for x in range(min(r, slit)):
        for c in range(n_classes):
            acc[c] += column[x, c]
    out = np.full(slit, -1, np.int16)
    for x in range(slit):
        add = x + r
        if add < slit:
            for c in range(n_classes):
                acc[c] += column[add, c]
        drop = x - r - 1
        if drop >= 0:
            for c in range(n_classes):
                acc[c] -= column[drop, c]
        own = centre[x]
        if own < 0:
            continue
        best = 0
        for c in range(1, n_classes):
            if acc[c] > acc[best]:
                best = c
        if acc[own] == acc[best]:
            best = own
        out[x] = best
    return out


@njit(cache=True, nogil=True)
def soft_line(probs, voters, centre, r, allowed):  # pragma: no cover - compiled
    """Arg max over the ``allowed`` classes of the probabilities ``probs`` ``(rows, slit, K)``
    summed over the voting pixels (``voters`` ``(rows, slit)``) of ``2r+1`` columns around each
    pixel, for the pixels of ``centre`` ``(slit,)`` int16 compact class indices that vote (>= 0).
    Tie: the lowest index.

    A window without any probability on the allowed classes (pixels without a spectrum get
    all-zero rows from ``line_probabilities``) has no arg max: the centre keeps its own class
    instead of falling to the lowest allowed index. "Without probability" is counted in voters
    (an exact integer), not read off the float sums, which the sliding add / subtract can leave
    a rounding residual away from 0. Probabilities are non-negative.
    Returns ``(slit,)`` int16, -1 where the centre pixel does not vote."""
    rows, slit, k = probs.shape
    column = np.zeros((slit, k), np.float64)
    with_mass = np.zeros(slit, np.int32)     # voters per column with probability on an allowed class
    for y in range(rows):
        for x in range(slit):
            if voters[y, x]:
                has_mass = False
                for c in range(k):
                    p = probs[y, x, c]
                    column[x, c] += p
                    if allowed[c] and p > 0:
                        has_mass = True
                if has_mass:
                    with_mass[x] += 1
    acc = np.zeros(k, np.float64)
    mass = 0
    for x in range(min(r, slit)):
        mass += with_mass[x]
        for c in range(k):
            acc[c] += column[x, c]
    out = np.full(slit, -1, np.int16)
    for x in range(slit):
        add = x + r
        if add < slit:
            mass += with_mass[add]
            for c in range(k):
                acc[c] += column[add, c]
        drop = x - r - 1
        if drop >= 0:
            mass -= with_mass[drop]
            for c in range(k):
                acc[c] -= column[drop, c]
        own = centre[x]
        if own < 0:
            continue
        if mass == 0:
            out[x] = own
            continue
        best = -1
        for c in range(k):
            if allowed[c] and (best < 0 or acc[c] > acc[best] + 1e-9 * max(1.0, abs(acc[best]))):
                best = c
        out[x] = best
    return out


_warm = False


def warm() -> None:
    """Compile (or load from the numba cache) both kernels for the exact argument types the
    streaming filter passes them, so the first filtered line of a run does not pay it.

    Numba compiles one specialization per argument type signature (dtype, ndim, layout, Python
    int vs NumPy integer), so the dummies below must match :meth:`SpatialLineFilter._decide`:
    int16 C window / centre, float32 C probs, bool C voters / allowed, Python int ``r`` and ``K``.
    Cheap and idempotent: the pipeline calls it before the camera starts."""
    global _warm
    if _warm:
        return
    window = np.zeros((3, 4), np.int16)
    centre = np.zeros(4, np.int16)
    majority_line(window, centre, 1, 2)
    probs = np.zeros((3, 4, 2), np.float32)
    voters = np.ones((3, 4), np.bool_)
    allowed = np.ones(2, np.bool_)
    soft_line(probs, voters, centre, 1, allowed)
    _warm = True


# ------------------------------------------------------------------ NumPy references (tests, offline checks)
def majority_reference(ids: np.ndarray, class_ids, fixed_ids, k: int, present=None) -> np.ndarray:
    """``majority`` on a whole ``(lines, slit)`` uint8 class map, written plainly.

    ``present`` ``(lines,)`` bool: rows that exist (False = lost line, does not vote)."""
    ids = np.asarray(ids)
    lines, slit = ids.shape
    present = np.ones(lines, bool) if present is None else np.asarray(present, bool)
    index, _ = _luts(class_ids, fixed_ids)
    compact = index[ids]
    compact[~present] = -1
    r = (k - 1) // 2
    out = ids.copy()
    order = np.asarray(class_ids, np.uint8)
    for y in range(lines):
        if not present[y]:
            continue
        for x in range(slit):
            own = compact[y, x]
            if own < 0:
                continue
            block = compact[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1]
            counts = np.bincount(block[block >= 0], minlength=len(order))
            best = int(counts.argmax())
            if counts[own] == counts[best]:
                best = own
            out[y, x] = order[best]
    return out


def soft_reference(ids: np.ndarray, probs: np.ndarray, class_ids, fixed_ids, k: int, present=None) -> np.ndarray:
    """``soft`` on a whole map: ``probs`` ``(lines, slit, K)`` with columns in ``class_ids`` order.

    A window without probability on the allowed classes keeps the centre pixel's id."""
    ids = np.asarray(ids)
    lines, slit = ids.shape
    present = np.ones(lines, bool) if present is None else np.asarray(present, bool)
    index, allowed = _luts(class_ids, fixed_ids)
    voters = index[ids] >= 0
    voters[~present] = False
    r = (k - 1) // 2
    out = ids.copy()
    order = np.asarray(class_ids, np.uint8)
    for y in range(lines):
        if not present[y]:
            continue
        for x in range(slit):
            if not voters[y, x]:
                continue
            ys, xs = slice(max(0, y - r), y + r + 1), slice(max(0, x - r), x + r + 1)
            total = (probs[ys, xs].astype(np.float64) * voters[ys, xs, None]).sum(axis=(0, 1))
            if total[allowed].sum() <= 0:
                continue                                      # no probability: keeps its own id
            total[~allowed] = -np.inf
            out[y, x] = order[int(total.argmax())]
    return out


def _luts(class_ids, fixed_ids):
    """(256,) int16 id -> compact class index (-1 = fixed: keeps its id, does not vote) and the
    (K,) bool classes that may win."""
    class_ids = np.asarray(class_ids, np.uint8).ravel()
    fixed = set(int(v) for v in np.asarray(list(fixed_ids), dtype=np.int64).ravel()) | set(FIXED_IDS)
    index = np.full(256, -1, np.int16)
    allowed = np.zeros(class_ids.size, bool)
    for j, cid in enumerate(class_ids):
        if int(cid) not in fixed and index[cid] < 0:
            index[cid] = j
            allowed[j] = True
    return index, allowed


# ------------------------------------------------------------------ streaming filter
class SpatialLineFilter:
    """The ring of the last lines and the release rule; one thread only (the pipeline's aggregator).

    ``push`` takes one line in line order (indices increasing, gaps = lost lines) and returns the
    lines that are now decided; ``flush`` decides the lines still held (truncated windows) and
    empties the ring. A ``payload`` travels with each line unchanged (the pipeline's result).
    Each returned item is ``(payload, ids, edge, mode_used)`` with ``ids`` a new uint8 array.
    """

    def __init__(self, mode: str = 'off', size: int = 3):
        self._rows: deque = deque()          # [line, ids, compact, probs, payload, emitted]
        self._index = np.full(256, -1, np.int16)
        self._allowed = np.zeros(0, bool)
        self._class_ids = np.zeros(0, np.uint8)
        self.mode, self.size = 'off', 3
        self.configure(mode, size)

    # -------------------------------------------------- settings
    @staticmethod
    def check(mode, size) -> tuple[str, int]:
        """``(mode, size)`` validated; ``ValueError`` names the allowed values."""
        if mode not in MODES:
            raise ValueError(f"spatial_filter.mode must be one of {', '.join(MODES)}, not {mode!r}")
        if isinstance(size, bool) or not isinstance(size, (int, np.integer)) or int(size) not in SIZES:
            raise ValueError(f"spatial_filter.size must be one of {', '.join(map(str, SIZES))}, not {size!r}")
        return str(mode), int(size)

    def configure(self, mode: str, size: int) -> None:
        """New mode / size. Call :meth:`flush` first: held lines are dropped here."""
        self.mode, self.size = self.check(mode, size)
        self._rows.clear()

    def set_classes(self, class_ids, fixed_ids=()) -> None:
        """The model's class ids (uint8, in its probability column order) and the ids that stay
        fixed (its background classes; 254 and 255 always are). Call :meth:`flush` first."""
        self._index, self._allowed = _luts(class_ids, fixed_ids)
        self._class_ids = np.asarray(class_ids, np.uint8).ravel().copy()
        self._rows.clear()

    @property
    def active(self) -> bool:
        return self.mode != 'off' and self._allowed.any()

    @property
    def delay_lines(self) -> int:
        return (self.size - 1) // 2 if self.active else 0

    @property
    def held(self) -> int:
        """Lines received and not released yet."""
        return sum(1 for row in self._rows if not row[5])

    # -------------------------------------------------- streaming
    def push(self, line: int, ids: np.ndarray, probs: np.ndarray | None = None, payload: Any = None) -> list:
        """Add camera line ``line`` (class ids ``(slit,)`` uint8, optional probabilities ``(slit, K)``
        in :meth:`set_classes` column order); return the lines decided now."""
        if not self.active:
            return [(payload, np.array(ids, dtype=np.uint8, copy=True), False, 'off')]
        line = int(line)
        if self._rows and line <= self._rows[-1][0]:
            raise ValueError(f"line {line} after line {self._rows[-1][0]}: lines must arrive in increasing order")
        ids = np.asarray(ids, dtype=np.uint8)
        compact = self._index[ids]
        if probs is not None:
            probs = np.asarray(probs, dtype=np.float32)
            if probs.shape != (ids.size, self._class_ids.size):
                probs = None                                  # another model's columns: decide by majority
        self._rows.append([line, ids, compact, probs, payload, False])
        return self._release(line - self.delay_lines)

    def flush(self) -> list:
        """Decide every held line with the lines present, then empty the ring."""
        if not self._rows:
            return []
        out = self._release(self._rows[-1][0])
        self._rows.clear()
        return out

    def _release(self, upto: int) -> list:
        r = self.delay_lines
        out = []
        for i, row in enumerate(self._rows):
            if row[5]:
                continue
            if row[0] > upto:
                break
            out.append(self._decide(i, r))
            row[5] = True
        # keep only what a later window can still need: lines >= the oldest held line - r
        held = [row[0] for row in self._rows if not row[5]]
        keep_from = (held[0] if held else (self._rows[-1][0] + 1 if self._rows else 0)) - r
        while self._rows and self._rows[0][0] < keep_from:
            self._rows.popleft()
        return out

    def _decide(self, i: int, r: int):
        rows = self._rows
        line = rows[i][0]
        window = [row for row in rows if abs(row[0] - line) <= r]
        edge = len(window) < 2 * r + 1
        centre = rows[i]
        own = centre[2]
        out_ids = centre[1].copy()
        if not (own >= 0).any():
            return centre[4], out_ids, edge, self.mode
        mode = self.mode
        if mode == 'soft' and any(row[3] is None for row in window):
            mode = 'majority'
        if mode == 'soft':
            probs = np.stack([row[3] for row in window])
            voters = np.stack([row[2] >= 0 for row in window])
            best = soft_line(probs, voters, own, r, self._allowed)
        else:
            stack = np.stack([row[2] for row in window])
            best = majority_line(stack, own, r, self._class_ids.size)
        decided = best >= 0
        out_ids[decided] = self._class_ids[best[decided]]
        return centre[4], out_ids, edge, mode
