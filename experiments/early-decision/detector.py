"""Replay the exploratory FloodNet candidate without any training dependencies."""
import argparse
import json
import math
from pathlib import Path
from itertools import groupby

MODEL = Path(__file__).with_name('results')/'candidate.json'
WET = 10/25.4


def decide(readings, tidal, model):
    """Return the first alarm, or None. Input is (seconds, inches), ordered by time.

    A repeated timestamp counts once but every depth contributes to the fit.
    Feed a whole timestamp together. A first dry or crossed look disqualifies the
    event. If a second look never arrives in time the model stays silent.
    """
    if not isinstance(tidal, bool):
        raise ValueError('Specify the tidal flag as a boolean')
    history = []
    start = previous = None
    k = -1
    stage = 0
    for sec, group in groupby(readings, key=lambda pair:pair[0]):
        if not math.isfinite(sec) or sec < 0 or (previous is not None and sec < previous):
            raise ValueError('Expected ordered nonnegative seconds')
        previous = sec
        if start is not None and sec-start > model['max_seconds']:
            break
        for _, x in group:
            if not math.isfinite(x) or x < 0:
                raise ValueError('Expected nonnegative finite depths in inches')
            if start is None:
                if x <= WET:
                    continue
                start = sec
            if x >= 4:
                return None
            history.append(((sec-start)/60,x))
        if start is None:
            continue
        k += 1
        params = model['stages'][stage]
        if k < params['k']:
            continue
        minute, depth = history[-1]
        if depth <= WET:
            return None
        center = sum(t for t,_ in history)/len(history)
        slope = sum((t-center)*y for t,y in history)/sum((t-center)**2 for t,_ in history)
        projection = depth + (35-minute)*max(0.,slope)
        z = params['bias'] + params['depth']*projection + params['tide']*int(tidal)
        if stage == 0:
            z -= model['penalty']
        if round(z,8) >= model['thresholds'][int(tidal)]:
            return dict(stage=stage+1, new_reading=k, alarm_seconds=sec-start,
                        alarm_minutes=minute, score=round(z,8))
        stage += 1
        if stage==len(model['stages']):
            break
    return None


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--site',required=True,choices=['tidal','non_tidal'])
    cli.add_argument('--readings',required=True,help='JSON pairs of seconds and inches')
    cli.add_argument('--model',type=Path,default=MODEL)
    args = cli.parse_args()
    result = decide(json.loads(args.readings),args.site=='tidal',
                    json.loads(args.model.read_text(encoding='utf8')))
    print(json.dumps(result))
