# -*- coding: utf-8 -*-
"""Regression results on the belt map: value codes, summary statistics, objects, colour map.

The pipeline's belt map is ``uint8`` (class ids; 255 = lost line). A regression model fills it
with *codes*: ``0 .. 253`` = the predicted value quantised over the model's valid range
(:func:`encode`), :data:`BACKGROUND_CODE` = no object (outside the object mask, or a pixel
without a valid spectrum) and 255 = lost line, as for classes. The ring, the lost lines, the
stride and the 256-bin counts of the pipeline work unchanged: the counts are a histogram of the
values. Exact statistics (sum, sum of squares) and the float values themselves travel beside it
(``Snapshot.value_stats`` / ``value_canvas``).

Pure numpy (no Qt): the GUI and the tests share it.
"""
from __future__ import annotations

import numpy as np

LEVELS = 254                          # codes 0 .. 253 carry a value
BACKGROUND_CODE = 254                 # no object here (the belt, an invalid spectrum)
LOST_CODE = 255                       # = pipeline.LOST_CLASS


def encode(values: np.ndarray, valid: np.ndarray, value_range: tuple) -> np.ndarray:
    """``uint8`` codes of ``values`` (``valid`` False -> :data:`BACKGROUND_CODE`); values outside
    ``value_range`` take the end codes 0 / 253 (the exact values stay in the value canvas)."""
    lo, hi = float(value_range[0]), float(value_range[1])
    scale = (LEVELS - 1) / (hi - lo)
    with np.errstate(invalid='ignore'):
        codes = np.rint((np.asarray(values, np.float32) - np.float32(lo)) * np.float32(scale))
    np.nan_to_num(codes, copy=False, nan=0.0, posinf=LEVELS - 1, neginf=0.0)
    np.clip(codes, 0, LEVELS - 1, out=codes)
    out = codes.astype(np.uint8)
    out[~np.asarray(valid, bool)] = BACKGROUND_CODE
    return out


def code_values(value_range: tuple) -> np.ndarray:
    """``(LEVELS,)`` value of every code (its bin centre)."""
    lo, hi = float(value_range[0]), float(value_range[1])
    return lo + np.arange(LEVELS, dtype=np.float64) * (hi - lo) / (LEVELS - 1)


def line_stats(values: np.ndarray, valid: np.ndarray, value_range: tuple) -> np.ndarray:
    """``[object pixels, sum, sum of squares, pixels outside value_range]`` of one line (float64)."""
    v = np.asarray(values, np.float64)[np.asarray(valid, bool)]
    if not v.size:
        return np.zeros(4)
    lo, hi = value_range
    return np.array([v.size, v.sum(), (v * v).sum(), np.count_nonzero((v < lo) | (v > hi))], np.float64)


def summary(stats: np.ndarray | None, counts: np.ndarray | None, value_range: tuple, background: int = 0) -> dict:
    """Summary of the scanned objects since the batch reset.

    Args:
        stats: ``line_stats`` summed over the lines (exact mean and SD).
        counts: ``(256,)`` pixels per code (median and percentiles, to the code's resolution).
        background: pixels of :data:`BACKGROUND_CODE` (for the object share).

    Returns:
        ``{'n', 'mean', 'sd', 'median', 'p10', 'p90', 'out_of_range', 'object_share'}`` (NaN where
        there is nothing yet).
    """
    out = {'n': 0, 'mean': np.nan, 'sd': np.nan, 'median': np.nan, 'p10': np.nan, 'p90': np.nan,
           'out_of_range': 0.0, 'object_share': 0.0}
    n = 0 if stats is None else float(stats[0])
    if n > 0:
        mean = stats[1] / n
        out.update(n=int(n), mean=float(mean),
                   sd=float(np.sqrt(max(stats[2] / n - mean * mean, 0.0))),
                   out_of_range=float(stats[3] / n))
    if counts is not None:
        hist = np.asarray(counts[:LEVELS], np.float64)
        total = hist.sum()
        if total > 0:
            out['median'], out['p10'], out['p90'] = (float(v) for v in
                                                      histogram_quantiles(hist, value_range, (0.5, 0.1, 0.9)))
        everything = total + background
        out['object_share'] = float(total / everything) if everything else 0.0
    return out


def histogram_quantiles(hist: np.ndarray, value_range: tuple, quantiles) -> np.ndarray:
    """Quantiles of the values a code histogram counts, interpolated inside the code bins."""
    hist = np.asarray(hist, np.float64)
    lo, hi = float(value_range[0]), float(value_range[1])
    step = (hi - lo) / (LEVELS - 1)
    centres = lo + np.arange(LEVELS) * step                         # bins around the code values, inside
    left = np.clip(centres - 0.5 * step, lo, hi)                     # the range (see range_shares)
    width = np.clip(centres + 0.5 * step, lo, hi) - left
    cumulative = np.concatenate([[0.0], np.cumsum(hist)])
    total = cumulative[-1]
    out = []
    for q in np.atleast_1d(quantiles):
        target = q * total
        k = int(np.clip(np.searchsorted(cumulative, target, side='left') - 1, 0, LEVELS - 1))
        inside = hist[k]
        frac = 0.5 if inside <= 0 else (target - cumulative[k]) / inside
        if k in (0, LEVELS - 1):                 # an end code: the range's end (e.g. values clipped to 0)
            out.append(float(centres[k]))
            continue
        out.append(float(np.clip(left[k] + frac * width[k], lo, hi)))
    return np.asarray(out)


def objects(values: np.ndarray, min_pixels: int = 20, max_objects: int = 50) -> list:
    """Connected object regions of a value map (NaN = no object), largest first.

    Returns:
        ``[{'pixels', 'mean', 'median', 'min', 'max', 'rows': (first, last), 'columns': (first, last)}]``
        for regions of at least ``min_pixels`` map pixels (8-connected).
    """
    from scipy import ndimage
    values = np.asarray(values, np.float32)
    present = np.isfinite(values)
    if not present.any():
        return []
    labels, count = ndimage.label(present, structure=np.ones((3, 3), bool))
    if count == 0:
        return []
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    keep = [k for k in np.argsort(sizes[1:])[::-1] + 1 if sizes[k] >= min_pixels][:max_objects]
    slices = ndimage.find_objects(labels)
    found = []
    for k in keep:
        sl = slices[k - 1]
        inside = labels[sl] == k
        v = values[sl][inside].astype(np.float64)
        found.append({'pixels': int(v.size), 'mean': float(v.mean()), 'median': float(np.median(v)),
                      'min': float(v.min()), 'max': float(v.max()),
                      'rows': (int(sl[0].start), int(sl[0].stop - 1)),
                      'columns': (int(sl[1].start), int(sl[1].stop - 1))})
    return found


# ----------------------------------------------------------------------------- colours ---

def _even(*colours) -> tuple:
    """Anchor colours at even positions 0 .. 1."""
    return tuple((k / (len(colours) - 1), c) for k, c in enumerate(colours))


#: colour maps of a value map: name -> (label, anchors (position 0..1, RGB), linearly interpolated).
#: Low values take the first colour. ``<name>_r`` is the same map reversed. Every map keeps its low
#: end away from black: black is the belt (no object).
COLORMAPS = {
    # ColorBrewer BrBG: dry sand brown -> cream -> deep teal (wet)
    'brbg': ('Brown – teal (dry → wet)', (
        (0.00, (140, 81, 10)), (0.20, (216, 179, 101)), (0.40, (246, 232, 195)), (0.55, (199, 234, 229)),
        (0.75, (90, 180, 172)), (0.90, (1, 102, 94)), (1.00, (0, 60, 48)))),
    # ColorBrewer YlGnBu: pale yellow -> deep blue (water)
    'ylgnbu': ('Yellow – blue', _even(
        (255, 255, 217), (237, 248, 177), (198, 233, 180), (126, 205, 187), (64, 181, 196), (29, 144, 192),
        (34, 93, 168), (36, 51, 146), (8, 29, 88))),
    # matplotlib viridis: perceptually uniform
    'viridis': ('Viridis (perceptually uniform)', _even(
        (68, 1, 84), (71, 45, 123), (59, 82, 139), (44, 114, 142), (33, 145, 140), (40, 174, 128),
        (94, 201, 98), (173, 220, 48), (253, 231, 37))),
    # matplotlib cividis: readable with colour-vision deficiency
    'cividis': ('Cividis (colour-blind safe)', _even(
        (0, 34, 78), (26, 56, 111), (67, 78, 108), (97, 101, 111), (125, 124, 120), (155, 148, 118),
        (188, 174, 108), (222, 201, 88), (254, 232, 56))),
    # Google turbo: rainbow with most contrast between near values (not for reading magnitudes)
    'turbo': ('Turbo (most contrast)', _even(
        (48, 18, 59), (64, 64, 162), (70, 107, 227), (66, 148, 255), (40, 188, 235), (24, 221, 194),
        (50, 242, 152), (109, 254, 98), (164, 252, 60), (205, 236, 52), (238, 207, 58), (253, 172, 52),
        (251, 126, 33), (235, 80, 14), (208, 47, 5), (169, 22, 1), (122, 4, 3))),
}
DEFAULT_COLORMAP = 'brbg'


def colormap_name(cmap: str | None) -> tuple:
    """``(base name, reversed)`` of a colour map name (``'viridis_r'`` -> ``('viridis', True)``);
    an unknown name is the default map."""
    name = str(cmap or DEFAULT_COLORMAP).strip().lower()
    reverse = name.endswith('_r')
    base = name[:-2] if reverse else name
    if base not in COLORMAPS:
        return DEFAULT_COLORMAP, False
    return base, reverse


def canonical_colormap(cmap: str | None) -> str:
    """``cmap`` as a known name (``'Viridis_R'`` -> ``'viridis_r'``; unknown -> the default)."""
    base, reverse = colormap_name(cmap)
    return f"{base}_r" if reverse else base


def colormap(t: np.ndarray, cmap: str = DEFAULT_COLORMAP) -> np.ndarray:
    """RGB ``uint8`` of positions ``t`` in [0, 1] (clipped) on the colour map ``cmap`` (see :data:`COLORMAPS`)."""
    base, reverse = colormap_name(cmap)
    t = np.clip(np.asarray(t, np.float64), 0.0, 1.0)
    if reverse:
        t = 1.0 - t
    anchors = COLORMAPS[base][1]
    stops = np.array([a for a, _ in anchors], np.float64)
    colours = np.array([c for _, c in anchors], np.float64)
    out = np.empty(t.shape + (3,), np.float64)
    for ch in range(3):
        out[..., ch] = np.interp(t, stops, colours[:, ch])
    return np.rint(out).astype(np.uint8)


def value_lut(value_range: tuple, display_range: tuple, background=(0, 0, 0), lost=(255, 0, 255),
              cmap: str = DEFAULT_COLORMAP) -> np.ndarray:
    """``(256, 3)`` belt-map LUT: codes over ``value_range`` coloured over ``display_range`` on ``cmap``."""
    lo, hi = float(display_range[0]), float(display_range[1])
    t = (code_values(value_range) - lo) / max(hi - lo, 1e-12)
    lut = np.zeros((256, 3), np.uint8)
    lut[:LEVELS] = colormap(t, cmap)
    lut[BACKGROUND_CODE] = background
    lut[LOST_CODE] = lost
    return lut


def colour_hex(value: float, display_range: tuple, cmap: str = DEFAULT_COLORMAP) -> str:
    lo, hi = float(display_range[0]), float(display_range[1])
    r, g, b = colormap((value - lo) / max(hi - lo, 1e-12), cmap)
    return f"#{int(r):02X}{int(g):02X}{int(b):02X}"


# ---------------------------------------------------------------------- sorting threshold ---

#: verdicts of a value against a sorting threshold, with their colours (map, donut, legend): in
#: range green, above amber, below red: only where no colour map is known (the display takes
#: :func:`verdict_colours`, the colour bar's own colours)
VERDICTS = ('below', 'in', 'above')
VERDICT_COLOURS = {'below': (208, 91, 91), 'in': (42, 154, 108), 'above': (224, 160, 48)}


def verdict_colours(display_range: tuple, lower: float, upper: float, cmap: str = DEFAULT_COLORMAP) -> dict:
    """``{verdict: (r, g, b)}`` taken from the colour bar: the colour map ``cmap`` at the middle of
    each verdict's part of the colour range ``display_range`` (below: lo..lower, in: lower..upper,
    above: upper..hi). A part outside the colour range takes the bar's colour at that end."""
    lo, hi = float(display_range[0]), float(display_range[1])
    span = max(hi - lo, 1e-12)

    def position(value: float) -> float:
        return min(max((float(value) - lo) / span, 0.0), 1.0)

    t_lower, t_upper = sorted((position(lower), position(upper)))
    middles = {'below': t_lower / 2.0, 'in': (t_lower + t_upper) / 2.0, 'above': (t_upper + 1.0) / 2.0}
    return {v: tuple(int(c) for c in colormap(np.array(t), cmap)) for v, t in middles.items()}


def verdict(value: float, lower: float, upper: float) -> str:
    """``'below'`` / ``'in'`` / ``'above'`` of ``value`` against the acceptable range
    ``lower <= value <= upper`` (both limits accepted); ``''`` for no value."""
    if value is None or not np.isfinite(value):
        return ''
    return 'below' if value < lower else 'above' if value > upper else 'in'


def range_shares(counts, value_range: tuple, lower: float, upper: float) -> tuple:
    """``(below, in, above)`` fractions of the object pixels a code histogram counts.

    A code covers a bin of ``(hi - lo) / (LEVELS - 1)`` around its value; a limit inside a bin
    splits its pixels in proportion, as :func:`histogram_quantiles` reads quantiles. ``(nan,)*3``
    when nothing is counted yet.
    """
    hist = np.asarray(counts[:LEVELS], np.float64) if counts is not None else np.zeros(LEVELS)
    total = hist.sum()
    if total <= 0:
        return (np.nan, np.nan, np.nan)
    lo, hi = float(value_range[0]), float(value_range[1])
    step = (hi - lo) / (LEVELS - 1)
    centres = lo + np.arange(LEVELS) * step
    # bin edges around the code values, inside the range: no value is below lo or above hi (the
    # end codes hold the range's ends, e.g. a value clipped to 0), so a limit at an end splits nothing
    left = np.clip(centres - 0.5 * step, lo, hi)
    width = np.maximum(np.clip(centres + 0.5 * step, lo, hi) - left, 1e-300)

    def below(x: float) -> float:
        return float((hist * np.clip((x - left) / width, 0.0, 1.0)).sum())

    under, over = below(float(lower)), total - below(float(upper))
    under, over = min(under, total), max(over, 0.0)
    return (under / total, max(total - under - over, 0.0) / total, over / total)


def threshold_lut(value_range: tuple, lower: float, upper: float, background=(0, 0, 0),
                  lost=(255, 0, 255), colours: dict | None = None) -> np.ndarray:
    """``(256, 3)`` belt-map LUT colouring each code by its :func:`verdict` (the code's value), in
    ``colours`` (:func:`verdict_colours`; default :data:`VERDICT_COLOURS`)."""
    colours = colours or VERDICT_COLOURS
    lut = np.zeros((256, 3), np.uint8)
    for code, value in enumerate(code_values(value_range)):
        lut[code] = colours[verdict(value, lower, upper)]
    lut[BACKGROUND_CODE] = background
    lut[LOST_CODE] = lost
    return lut


# ------------------------------------------------------------------------- live window ---

LIVE_SECONDS = 10.0                   # Live statistics: the object pixels of the last 10 s


class LiveWindow:
    """The statistics of the last :attr:`seconds` from the batch's cumulative ones.

    The pipeline gives counts (256-bin code histogram) and ``line_stats`` summed since the batch
    reset; :meth:`push` keeps them with their time and returns the difference to the newest pair
    at least :attr:`seconds` old (the oldest one while the window is not full yet). A count that
    goes down (Reset Batch, a new model) starts the window again.
    """

    def __init__(self, seconds: float = LIVE_SECONDS) -> None:
        self.seconds = float(seconds)
        self._history: list = []          # [(time, counts float64, stats float64)], oldest first

    def clear(self) -> None:
        self._history.clear()

    def push(self, t: float, counts, stats) -> tuple:
        """``(counts, stats)`` of the window ending at time ``t`` (seconds, monotonic)."""
        counts = np.asarray(counts, np.float64).copy()
        stats = np.zeros(4) if stats is None else np.asarray(stats, np.float64).copy()
        if self._history and (counts < self._history[-1][1]).any():
            self._history.clear()
        if not self._history:
            self._history.append((t - 1e-9, np.zeros_like(counts), np.zeros_like(stats)))
        self._history.append((t, counts, stats))
        cut = t - self.seconds
        while len(self._history) > 2 and self._history[1][0] <= cut:
            self._history.pop(0)          # keep one pair at or before the window's start
        _, base_counts, base_stats = self._history[0]
        return np.maximum(counts - base_counts, 0.0), stats - base_stats

    @property
    def span(self) -> float:
        """Seconds the window holds now (less than :attr:`seconds` just after a reset)."""
        return self._history[-1][0] - self._history[0][0] if len(self._history) > 1 else 0.0
