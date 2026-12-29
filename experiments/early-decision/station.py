"""Portable station-history candidate. Only standard Python is needed for inference."""
from bisect import bisect_right
import json
import math
from pathlib import Path

WET = 10/25.4
NAMES = ['log_depth','log_initial','growth','last_rate','log_projection',
         'clipped_growth','drawdown','sampling_delay','log_count','upgrade_fraction',
         'peak_mean','height','recent_fraction','log_repeat_count','repeat_peak']
MODEL = Path(__file__).with_name('results')/'station_model.json'


def memory(past, start, height):
    """past holds (UTC second of first wet reading, observed 35-minute peak in inches)
    for the same sensor only. The list can contain more recent events, which are ignored.
    """
    cutoff = start-86400
    usable = sorted((s,peak) for s,peak in past if s<=cutoff)
    z = [v for _,v in usable]
    earlier = [v for s,v in usable if s<cutoff]
    near_day = [v for s,v in usable if s<cutoff and abs((start-s)/3600-24.84)<2]

    def fraction(values):
        return (1+sum(x>=4 for x in values))/(4+len(values))

    return [math.log1p(len(z)), fraction(z), (8+sum(min(v,8) for v in z))/(4+len(z)),
            min(20,height or 0)/10, fraction(earlier[-10:]), math.log1p(len(near_day)),
            min(6,max(near_day,default=0))]


def curve(t,d,k):
    """Use only the observed prefix ending at index k. t[0] must equal zero."""
    if (k>=len(t) or t[k]>min(600,60*k+180) or t[k]<=t[k-1] or
            d[k]<=WET or max(d[:k+1])>=4):
        return None
    m = t[k]/60
    rate = (d[k]-d[0])/max(.5,m)
    last = (d[k]-d[k-1])/max(.5,(t[k]-t[k-1])/60)
    return [math.log(d[k]),math.log(d[0]),math.asinh(rate/.12),math.asinh(last/.12),
            math.log1p(d[k]+(35-m)*max(0.,rate)),min(.2,rate),
            max(-.4,d[k]-max(d[:k+1])),min(m-k,2)]


def decide(readings,tidal,height,wet_utc,prior_events,model=None):
    """readings starts with [0, first wet depth]. Units are seconds and inches."""
    if model is None:
        model = json.loads(MODEL.read_text(encoding='utf8'))
    if not isinstance(tidal,bool):
        raise ValueError('Expected a boolean tide flag')
    if not readings:
        return None
    t,d = zip(*readings)
    if (t[0]!=0 or d[0]<=WET or any(b<a for a,b in zip(t,t[1:])) or
            any(not math.isfinite(x) or x<0 for x in (*t,*d))):
        raise ValueError('Expected ordered readings from first wet, in seconds and inches')
    hist = memory(prior_events,wet_utc,height)
    group = model['groups'][int(tidal)]
    for stage in group['stages']:
        k = stage['k']
        x = curve(t,d,k)
        if x is None:
            return None
        z = stage['bias']+sum(w*f for w,f in zip(stage['weights'],x+hist,strict=True))
        if z>=group['cutoff']:
            return t[k]
    return None


def past_peak(seconds,depths):
    return max(depths[:bisect_right(seconds,2100)])
