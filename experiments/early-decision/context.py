"""Causal replay of station context using the FloodNet event archive."""
from bisect import bisect_right
from collections import defaultdict
from datetime import datetime
import json
import math

from study import Data, MINUTES, NYC, SCHEDULES, fl, key_for, np, save

EPOCH = datetime(1970,1,1)
CORE = ['log_projection','log_depth','tidal','tidal_log_projection','tidal_log_depth']
HIST = ['station_rate','log_station_count']
NETWORK = ['log_active','log_high','log_peak','log_tidal_active','log_tidal_high','log_near','log_near_high']


def stream():
    """Construct raw observations without consulting the quality-filtered target set."""
    events = fl.records(NYC/'events.csv')
    sites = {r['Sensor ID']:(float(r['Latitude']), float(r['Longitude']),
                             int(r['Tidally Influenced']=='Yes')) for r in fl.records(NYC/'sites.csv')}
    all_points, anchor = [], {}
    for r in events:
        site = r['Sensor ID']
        dt = datetime.strptime(r['Flood Start Datetime (GMT)'],fl.FMT)
        start = int((dt-EPOCH).total_seconds())
        ts = json.loads(r['Time Series Depth Timestamps (seconds)'])
        depths = json.loads(r['Time Series Depth Values (inches)'])
        key = site+'|'+dt.isoformat()
        anchor[key] = start + next(t for t,x in zip(ts,depths) if x>fl.WET)
        all_points.extend((start+t,site,x) for t,x in zip(ts,depths))
    all_points.sort(key=lambda p:p[0])
    return anchor, sites, all_points


def nearby(site, readings, sites):
    """Use the latest observation of each *other* station in a trailing five-minute window."""
    lat, lon, _ = sites[site]
    last = {s:x for _,s,x in readings if s!=site}
    active = high = peak = tidal = tidal_high = near = near_high = 0
    for s, x in last.items():
        if x <= fl.WET:
            continue
        y, z, g = sites[s]
        close = ((lat-y)*111)**2 + ((lon-z)*84)**2 <= 25  # approx. 5 km in NYC
        active += 1
        high += x>=4
        peak = max(peak,min(8,x))
        tidal += g
        tidal_high += g*(x>=4)
        near += close
        near_high += close*(x>=4)
    return [math.log1p(v) for v in (active,high,peak,tidal,tidal_high,near,near_high)]


def network_inputs(data, raw, delay=0):
    anchor, sites, pts = raw
    times = [p[0] for p in pts]
    net = {}
    for m in MINUTES:
        values = []
        for key in data.key:
            s = key.split('|')[0]
            cut = anchor[key] + 60*m - delay
            a,b = bisect_right(times,cut-300),bisect_right(times,cut)
            values.append(nearby(s,pts[a:b],sites))
        net[m] = np.array(values)
    return net


def station_history(data):
    """Smoothed site statistics. No updates from calibration or test labels."""
    counts = defaultdict(lambda:[0,0])
    prior = np.zeros((data.n,2))
    for block in np.unique(data.block):
        ids = np.flatnonzero(data.block==block)
        for i in ids:
            s = data.key[i].split('|')[0]
            n, pos = counts[s]
            prior[i] = [(pos+2)/(n+8),math.log1p(n)]
        for i in ids[data.train[ids]]:
            s = data.key[i].split('|')[0]
            counts[s][0] += 1
            counts[s][1] += int(data.positive[i])
    return prior, dict(counts)


def add_features(data, net):
    history, counts = station_history(data)
    for m in MINUTES:
        p = np.log1p(data.X['base',m][:,0])
        d = np.log1p(data.X['shape',m][:,0])
        g = data.tidal
        core = np.column_stack([p,d,g,p*g,d*g])
        data.X['log',m] = core
        data.X['history',m] = np.column_stack([core,history])
        data.X['network',m] = np.column_stack([core,net[m]])
        data.X['both',m] = np.column_stack([core,history,net[m]])
        data.X['shape_net',m] = np.column_stack([data.X['shape',m],net[m]])
    data.cache = {}
    return counts


def calibrate(data, scores, sch, mode, budget=.10):
    if mode != 'pooled':
        return data.alarm(scores,sch,mode,budget)
    valid = data.valid
    try:
        data.valid = (data.valid | data.extended) & ~data.train
        return data.alarm(scores,sch,'locked',budget)
    finally:
        data.valid = valid


def screen():
    d = Data()
    raw = stream()
    net = network_inputs(d,raw)
    rows = []
    for period in ('prior','main'):
        d.split(period)
        add_features(d,net)
        for family in ('base','log','history','network','both','shape_net'):
            for sch in SCHEDULES:
                z = d.plan(sch,family)
                for mode in ('matched','locked','pooled'):
                    when, cut = calibrate(d,z,sch,mode)
                    rows.append(dict(period=period,policy=key_for(family,sch),mode=mode,
                                     **d.metrics(when,d.test)))
        print(period,'completed',flush=True)
    save('round2',rows)
    sensitivity = []
    for delay in (0,60,180):
        inputs = net if delay==0 else network_inputs(d,raw,delay)
        for period in ('prior','main'):
            d.split(period)
            add_features(d,inputs)
            for family in ('log','network','both'):
                for sch in [(2,5),(2,8)]:
                    z = d.plan(sch,family)
                    for mode in ('matched','locked'):
                        when,_ = calibrate(d,z,sch,mode)
                        sensitivity.append(dict(period=period,delay_s=delay,policy=key_for(family,sch),
                                                mode=mode,**d.metrics(when,d.test)))
    save('neighbor_delays',sensitivity)


if __name__=='__main__':
    screen()
