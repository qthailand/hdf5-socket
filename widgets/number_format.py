# -*- coding: utf-8 -*-
"""Display formats for counters that grow without bound (pixels, lines, run time).

The data grows, the layout does not: a count is shown in at most ~7 characters (``985.62K``,
``10.75M``, ``1.26B``) and a duration never wraps at 24 h (``3d 02:38:45``). Widgets show the exact
value in a tooltip; shares are always computed from the exact integers, never from these strings.
"""
from __future__ import annotations

_UNITS = ('', 'K', 'M', 'B', 'T', 'P', 'E')

#: widest strings the formats below produce, for fixed column widths
WIDEST_COMPACT = '999.99M'
WIDEST_DURATION = '99d 23:59:59'


def compact(value: int | float, decimals: int = 2) -> str:
    """``12540`` -> ``12.54K``, ``10750296`` -> ``10.75M``, ``1258705000`` -> ``1.26B``; below 1000 as is.

    A value that rounds up to the next unit moves there (``999995`` -> ``1.00M``, not ``1000.00K``).
    """
    n = abs(int(value))
    sign = '-' if value < 0 else ''
    if n < 1000:
        return f"{sign}{n}"
    unit = 0
    scaled = float(n)
    while unit < len(_UNITS) - 1 and round(scaled, decimals) >= 1000.0:
        scaled /= 1000.0
        unit += 1
    return f"{sign}{scaled:.{decimals}f}{_UNITS[unit]}"


def duration(seconds: float) -> str:
    """``HH:MM:SS`` below a day, ``Dd HH:MM:SS`` from 24 h on (never back to 00:00:00)."""
    total = max(0, int(seconds))
    days, rest = divmod(total, 86400)
    hours, rest = divmod(rest, 3600)
    minutes, secs = divmod(rest, 60)
    clock = f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{days}d {clock}" if days else clock
