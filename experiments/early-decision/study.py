"""Forward historical comparison on NYC FloodNet. See protocol.md."""
from pathlib import Path
import csv
import hashlib
import json
import math
import sys
import os

for var in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS'):
    os.environ[var] = '1'

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import local, features

HERE = Path(__file__).resolve().parent
NYC = HERE.parents[1] / 'nyc'
OUT = HERE / 'results'
sys.path.insert(0, str(NYC))
import first_look as fl

SCHEDULES = [(2,), (3,), (4,), (5,), (2,5), (2,6), (2,8), (3,6), (4,7), (5,8)]
MINUTES = sorted({m for s in SCHEDULES for m in s})
PRODUCT = json.loads((NYC/'model.json').read_text(encoding='utf8'))


def save(name, rows, dest=OUT):
    dest.mkdir(parents=True, exist_ok=True)
    with (dest/(name+'.csv')).open('w', encoding='utf8', newline='') as file:
        w = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


class Data:
    def __init__(self):
        self.hashes = {f:hashlib.sha256((NYC/f).read_bytes()).hexdigest()
                       for f in ('events.csv','sites.csv')}
        assert self.hashes == json.loads((NYC/'result/cohort.json').read_text())['sources']
        self.rows, self.excluded = fl.load_events(NYC)
        self.n = len(self.rows)
        for name in ('date','positive','last_low','block','tidal','key'):
            setattr(self, name, np.array([r[name] for r in self.rows]))
        assert len(set(self.key)) == self.n
        self.jitter = np.array([int(hashlib.sha256(k.encode()).hexdigest()[:12],16)/16**12*1e-9
                                for k in self.key])
        self.ok, self.last, self.X = {}, {}, {}
        for m in MINUTES:
            xs = [local(r['t'], r['d'], m) for r in self.rows]
            self.ok[m] = np.array([x is not None for x in xs])
            self.last[m] = np.array([x['last_time'] if x else -1 for x in xs])
            for family in ('base','shape'):
                self.X[family,m] = np.array([features(x, g, family) if x else [0.]*(2 if family=='base' else 11)
                                             for x, g in zip(xs, self.tidal)])
            for r, x in zip(self.rows, xs):
                o = fl.snapshot(r['t'],r['d'],m)
                assert (o.reason == 'ok') == (x is not None)
                if x:
                    assert abs(x['projection'] - o.projection) < 1e-10

    def split(self, period, bounds=None):
        train_end, valid_start, test_start, end = bounds or fl.PERIODS[period]
        self.period = period
        self.test_start = test_start
        self.train = self.date < train_end
        self.extended = self.date < valid_start
        self.valid = (self.date >= valid_start) & (self.date < test_start)
        self.test = (self.date >= test_start) & (self.date < end)
        self.cache = {}
        for a, b in [(self.extended,self.valid), (self.extended,self.test), (self.valid,self.test)]:
            assert not set(self.block[a]) & set(self.block[b])

    def eligible(self, m, first=None):
        if first is None:
            return self.ok[m]
        return self.ok[m] & self.ok[first] & (self.last[m] > 60*first)

    def stage(self, m, first, family, extended, forest):
        key = m, first, family, extended, forest
        if key in self.cache:
            return self.cache[key]
        ok = self.eligible(m, first)
        fit = (self.extended if extended else self.train) & ok & (~self.positive | (self.last_low >= m+5))
        X = self.X[family,m]
        if forest:
            model = RandomForestClassifier(n_estimators=200, min_samples_leaf=10, random_state=42, n_jobs=1)
            model.fit(X[fit], self.positive[fit])
            p = model.predict_proba(X)[:,1].clip(1e-6,1-1e-6)
            z = np.log(p/(1-p))
        else:
            strength = 1.0 if family=='base' else 10.0
            reg = (dict(alpha=strength) if 'alpha' in LogisticRegression().get_params()
                   else dict(C=1/strength))
            model = make_pipeline(StandardScaler(), LogisticRegression(**reg, max_iter=2000))
            model.fit(X[fit], self.positive[fit])
            z = model.decision_function(X)
        self.cache[key] = np.where(ok, z, -np.inf), model
        return self.cache[key]

    def plan(self, schedule, family='base', extended=False, forest=False, penalty=math.log(2)):
        cols = []
        for stage, m in enumerate(schedule):
            z, _ = self.stage(m, schedule[0] if stage else None, family, extended, forest)
            cols.append(z - (penalty if not stage and len(schedule)>1 else 0.))
        return np.round(np.column_stack(cols),8)

    def product(self):
        cols = []
        for j,m in enumerate((5,8)):
            f = PRODUCT['params'][j]
            score = f['bias'] + f['tide']*self.tidal + f['depth']*self.X['base',m][:,0]
            cols.append(np.where(self.eligible(m,5 if j else None),score,-np.inf))
        return np.column_stack(cols)

    def limits(self, scores, mode, budget, mask=None, stratify=True):
        if mode == 'product':
            return PRODUCT['cutoffs']
        if mask is None:
            mask = self.test
        source = self.valid if mode == 'locked' else mask
        rank = scores.max(axis=1)
        if mode == 'matched':
            rank = rank + self.jitter
        return [float(fl.cutoff(rank[source & ~self.positive & ((self.tidal==g) if stratify else True)],
                                budget, locked=mode=='locked')) for g in (False,True)]

    def alarm(self, scores, schedule, mode, budget=.10, mask=None, stratify=True):
        thresholds = self.limits(scores, mode, budget, mask, stratify)
        limit = np.array(thresholds)[self.tidal.astype(int)]
        ranked = scores+self.jitter[:,None] if mode=='matched' else scores
        hit = np.isfinite(scores) & (ranked >= limit[:,None])
        return np.where(hit,np.array(schedule),np.inf).min(axis=1), thresholds

    def metrics(self, when, mask):
        a = np.isfinite(when)
        y = self.positive
        lead = (np.rint(self.last_low * 60) - np.rint(when * 60)) / 60
        tp = mask & y & a
        good = tp & (lead>=5)
        n, pos, fp, timely, alerted_tp = map(lambda x:int(x.sum()), (mask, mask&y, mask&~y&a, good, tp))
        def fraction(x,den):
            return round(x/den,6) if den else None
        return dict(n=n,pos=pos,fp=fp,timely=timely,late=alerted_tp-timely,miss=pos-alerted_tp,
                    timely_recall=fraction(timely,pos),fpr=fraction(fp,n-pos),
                    precision=fraction(alerted_tp,alerted_tp+fp),accuracy=fraction(alerted_tp+n-pos-fp,n),
                    timely_precision=fraction(timely,alerted_tp+fp),
                    before5=int(sum(good & (when<5))),by5=int(sum(good & (when<=5))),
                    lead10=int(sum(tp & (lead>=10))),lead15=int(sum(tp & (lead>=15))),
                    mean_alarm_timely=round(float(when[good].mean()),4) if timely else None)


def first_round(data):
    for name, family, ext, forest in [('base','base',False,False),('shape','shape',False,False),
                                      ('shape_ext','shape',True,False),('forest','shape',False,True),
                                      ('forest_ext','shape',True,True),('base_ext','base',True,False)]:
        for schedule in SCHEDULES:
            yield name, schedule, data.plan(schedule, family, ext, forest)


def key_for(name, schedule):
    return name+'_'+'_'.join(map(str,schedule))


def screen():
    data = Data()
    rows = []
    for period in ('prior','main'):
        data.split(period)
        for name, sch, scores in first_round(data):
            for mode in ('matched','locked'):
                when, cut = data.alarm(scores, sch, mode)
                rows.append(dict(period=period,policy=key_for(name,sch),mode=mode,
                                 **data.metrics(when,data.test)))
        print(period, 'completed', flush=True)
    save('round1',rows)


if __name__=='__main__':
    screen()
