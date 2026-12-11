# -*- coding: utf-8 -*-
"""Otsu's threshold for the object mask ("Object mask: mean input >=", the Auto button).

The object mask calls a pixel belt when the mean of its model input bands is below a value. Auto
takes that mean of every pixel of the newest model-input lines (the spectrum history) and puts the
threshold between the two groups Otsu finds (the dark belt and the brighter objects). It is set
once, on the click: a line with only belt has no second group, so a threshold per line would
split the belt itself.

:func:`object_means` is the mean the mask compares (``pipeline.input_mean`` for a classification
model, the regression model's own input mean for a regression model), :func:`otsu_threshold` the
threshold of those means.
"""
from __future__ import annotations

import numpy as np

#: histogram bins of :func:`otsu_threshold`
OTSU_BINS = 1024
#: pixels :func:`object_means` keeps at most (an even sample of them)
MAX_PIXELS = 400_000
#: :func:`split_score` below this: no clear two groups (one group alone scores 0.64 - 0.75)
CLEAR_SPLIT = 0.8


def object_means(classifier, spectra: np.ndarray, columns, max_pixels: int = MAX_PIXELS) -> np.ndarray:
    """``(n,)`` float32: the mean of the model input bands of the pixels of ``spectra`` (``(..., C)``
    model inputs, e.g. ``Pipeline.spectrum_snapshot``), as the object mask of ``classifier``
    computes it; an even sample of at most ``max_pixels`` pixels, the non-finite means left out."""
    flat = np.asarray(spectra).reshape(-1, np.asarray(spectra).shape[-1])
    if flat.shape[0] > max_pixels:
        flat = flat[np.linspace(0, flat.shape[0] - 1, max_pixels).astype(np.intp)]
    if getattr(classifier, 'task', 'classification') == 'regression':
        means = classifier.input_means(flat, columns)
    else:
        from pipeline import input_mean
        means = input_mean(flat, columns)
    means = np.asarray(means, np.float32)
    return means[np.isfinite(means)]


def split_score(values: np.ndarray, threshold: float) -> float:
    """Otsu's effectiveness of ``threshold`` on ``values``: the between-class variance over the total
    variance, 0 (no split) .. 1 (two points). One group gives no less than that either (a normal
    one 0.64, a flat one 0.75), so only about :data:`CLEAR_SPLIT` or more says two groups (a belt
    with objects on it: 0.9 and more in the Kratom_231169 cubes)."""
    values = np.asarray(values, np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    total = values.var() if values.size else 0.0
    if not total > 0:
        return 0.0
    low = values < threshold
    w0 = low.mean()
    if w0 in (0.0, 1.0):
        return 0.0
    return float(w0 * (1 - w0) * (values[low].mean() - values[~low].mean()) ** 2 / total)


def otsu_threshold(values: np.ndarray, bins: int = OTSU_BINS) -> float | None:
    """Otsu's threshold of ``values`` (the value maximising the between-class variance of the two
    groups below and at / above it); ``None`` with fewer than two distinct finite values. The 0.1 %
    tails are left out of the histogram range, so that a few hot or dead pixels do not squeeze the
    two groups into a handful of bins."""
    values = np.asarray(values, np.float64).reshape(-1)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return None
    lo, hi = np.percentile(values, [0.1, 99.9])
    if not hi > lo:
        lo, hi = float(values.min()), float(values.max())
        if not hi > lo:
            return None
    counts, edges = np.histogram(np.clip(values, lo, hi), bins=bins, range=(lo, hi))
    centres = 0.5 * (edges[:-1] + edges[1:])
    weight = counts.astype(np.float64)
    w0 = np.cumsum(weight)                          # pixels in bins 0..i (below the edge i + 1)
    total = w0[-1]
    w1 = total - w0
    m0 = np.cumsum(weight * centres)
    with np.errstate(divide='ignore', invalid='ignore'):
        mu0 = m0 / w0
        mu1 = (m0[-1] - m0) / w1
        between = w0 * w1 * (mu0 - mu1) ** 2
    between[~np.isfinite(between)] = -1.0
    best = between.max()
    if best <= 0:
        return None
    # a plateau of equal maxima (an empty gap between the groups): its middle
    top = np.flatnonzero(between >= best * (1 - 1e-12))
    i = int(top[len(top) // 2]) if top[-1] - top[0] + 1 == len(top) else int(top[0])
    return float(edges[i + 1])
