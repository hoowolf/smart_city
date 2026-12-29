"""Prefix-only inference. Minutes are relative to the first point above 10 mm."""
import math
from bisect import bisect_right

WET = 10 / 25.4
SHAPE = ('depth', 'compressed_rate', 'recent_rate', 'rising_fraction', 'drawdown')
SHAPE_NAMES = [*SHAPE, 'tidal', *('tidal_' + x for x in SHAPE)]


def local(t, d, minute):
    """Input t,d already anchored at first wet. Never use a sample after the cut."""
    cut = minute * 60
    j = bisect_right(t, cut) - 1
    if j < 0 or t[j] <= 0 or max(d[:j+1]) >= 4 or cut - t[j] > 180 or d[j] <= WET:
        return None
    # Keep the last observation at a timestamp, avoid division by zero.
    h = list(dict(zip(t[:j+1], d[:j+1])).items())
    last = d[j]
    rate = (last - d[0]) * 60 / t[j]
    recent = (last - h[-2][1]) * 60 / (t[j] - h[-2][0])
    rising = sum(b[1] > a[1] for a, b in zip(h, h[1:])) / (len(h)-1)
    shape = [last, math.asinh(10 * rate), math.asinh(10 * recent), rising,
             max(d[:j+1]) - last]
    return dict(projection=last + (35-minute)*max(0., rate), shape=shape,
                last_time=t[j])


def features(x, tidal, family):
    g = int(tidal)
    if family == 'base':
        return [x['projection'], g]
    s = x['shape']
    return [*s, g, *(g*v for v in s)]
