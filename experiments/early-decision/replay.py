"""Replay a historical case from the project without NumPy, SciPy or scikit-learn."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import station
import detector

NYC = Path(__file__).resolve().parents[2]/'nyc'
EXAMPLE = 'BK-richardson-st-n-11th-st-1x59w1|2026-07-18T16:11:17'


def main(key):
    sensor = key.split('|')[0]
    with (NYC/'sites.csv').open(encoding='utf8',newline='') as f:
        site = next((r for r in csv.DictReader(f) if r['Sensor ID']==sensor),None)
    if site is None:
        raise ValueError('No such Sensor ID')
    tide = site['Tidally Influenced']=='Yes'
    height = float(site['Sensor Ground Height Above Local Low Point (inches)'] or 0)
    past = []
    target = None
    with (NYC/'events.csv').open(encoding='utf8',newline='') as f:
        for r in csv.DictReader(f):
            if r['Sensor ID']!=sensor:
                continue
            dt = datetime.strptime(r['Flood Start Datetime (GMT)'],'%m/%d/%Y %I:%M:%S %p')
            t = json.loads(r['Time Series Depth Timestamps (seconds)'])
            d = json.loads(r['Time Series Depth Values (inches)'])
            first = next(i for i,v in enumerate(d) if v>station.WET)
            start = int(dt.replace(tzinfo=timezone.utc).timestamp())+t[first]
            elapsed,depths = [s-t[first] for s in t[first:]],d[first:]
            if sensor+'|'+dt.isoformat()==key:
                target = start,list(zip(elapsed,depths))
            else:
                past.append((start,station.past_peak(elapsed,depths)))
    if target is None:
        raise ValueError('Event key not found')
    at, readings = target
    history = [(s,v) for s,v in past if s<=at-86400]
    strict = json.loads((station.MODEL.parent/'conservative_model.json').read_text())
    simple = json.loads(detector.MODEL.read_text())
    def score(data):
        args = data,tide,height,at,history
        basic = detector.decide(data,tide,simple)
        return {'station':station.decide(*args),'shared-0.70':station.decide(*args,model=strict),
                'simple17':None if basic is None else basic['alarm_seconds']}
    alarm = score(readings)
    for i,(t,x) in enumerate(readings):
        if t>600:
            break
        assert score(readings[:i+1])=={n:(s if s is not None and s<=t else None) for n,s in alarm.items()}
    j = next((j for j,(t,x) in enumerate(readings) if t<=2100 and x>=4),None)
    print(json.dumps(dict(key=key,tidal=tide,previous_events=len(history),alarm_seconds=alarm,
                          last_low_seconds=readings[j-1][0] if j else None,
                          crossing_seconds=readings[j][0] if j is not None else None),indent=2))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('key',nargs='?',default=EXAMPLE)
    main(parser.parse_args().key)
