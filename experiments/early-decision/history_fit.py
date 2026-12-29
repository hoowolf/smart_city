"""Rebuild the supplied station-history model and test variants on repository CSVs."""
from collections import defaultdict
from datetime import datetime
import math
import json

from study import NYC, fl, np
from station import NAMES, curve, memory, past_peak, WET
from scipy.optimize import minimize
from scipy.special import expit

SCHEDULE = ((1,4),(2,7))
EPOCH = datetime(1970,1,1)
VARIANTS = ('station','single','no_history','no_repeat','no_fast','static',
            'all_17','all_27','stretch','adaptive','adaptive6','same_train','shared','mixed')


def logistic(x, y):
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale<1e-6] = 1.
    X = np.column_stack([np.ones(len(x)), (x-center)/scale])
    def objective(w):
        z = X@w
        loss = (np.logaddexp(0,z)-y*z).sum()+5.*(w[1:]@w[1:])
        gradient = X.T@(expit(z)-y)+10*np.r_[0,w[1:]]
        return loss,gradient
    fit = minimize(objective,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True,
                   options={'maxiter':500,'ftol':1e-11})
    if not fit.success:
        raise ValueError(fit.message)
    w = fit.x[1:]/scale
    return np.r_[fit.x[0]-center@w,w]


class Stations:
    def __init__(self,data):
        self.d = data
        self.height = {r['Sensor ID']:float(r['Sensor Ground Height Above Local Low Point (inches)'] or 0)
                       for r in fl.records(NYC/'sites.csv')}
        self.history = defaultdict(list)
        self.anchor = {}
        for row in fl.records(NYC/'events.csv'):
            s = row['Sensor ID']
            dt = datetime.strptime(row['Flood Start Datetime (GMT)'],fl.FMT)
            ts = json.loads(row['Time Series Depth Timestamps (seconds)'])
            ds = json.loads(row['Time Series Depth Values (inches)'])
            i = next(i for i,v in enumerate(ds) if v>WET)
            start = int((dt-EPOCH).total_seconds())+ts[i]
            self.anchor[s+'|'+dt.isoformat()] = start
            peak = past_peak([t-ts[i] for t in ts[i:]],ds[i:])
            self.history[s].append((start,peak))
        for items in self.history.values():
            items.sort()
        self.sensors = [key.split('|')[0] for key in data.key]
        self.hist = self.design()
        self.local, self.time = {}, {}
        for k in (1,2,4,6,7):
            X = np.zeros((data.n,8))
            t = np.full(data.n,np.inf)
            for i,r in enumerate(data.rows):
                values = curve(r['t'],r['d'],k)
                if values:
                    X[i]=values
                    t[i]=r['t'][k]/60
            self.local[k], self.time[k] = X, t
        self.cache = {}

    def design(self,stop=None):
        values = []
        for key,s in zip(self.d.key,self.sensors):
            at = self.anchor[key]
            past = self.history[s]
            if stop is not None and at>=stop:
                past = [(sec,peak) for sec,peak in past if sec+2100<stop]
            values.append(memory(past,at,self.height[s]))
        return np.array(values)

    def stage(self,k,g,variant):
        v = variant if variant in ('no_history','no_repeat','no_fast','static','same_train','shared','mixed') else 'station'
        d = self.d
        key = (d.period,k,g,v)
        if key in self.cache:
            return self.cache[key]
        X = np.column_stack([self.local[k],self.hist])
        if v=='no_history':
            X = X[:,[*range(8),11]]
        if v=='no_repeat':
            X = X[:,:13]
        ok = np.isfinite(self.time[k])
        train = (d.train if v=='same_train' else d.extended)&(d.tidal==g)&ok
        if v in ('shared','mixed'):
            X = np.column_stack([X,d.tidal])
            train = d.extended & ok
        if v=='no_fast':
            train &= ~d.positive|(np.rint(d.last_low*60)>=np.rint(self.time[k]*60)+300)
        params = logistic(X[train],d.positive[train].astype(float))
        if v=='static':
            X = np.column_stack([self.local[k],self.fixed_history])
        score = np.where(ok,X@params[1:]+params[0],-np.inf)
        if v=='mixed':
            score = (score+self.stage(k,g,'station')[0])/2
        obj = dict(k=k,bias=float(params[0]),weights=params[1:].tolist(),n=int(train.sum()))
        self.cache[key] = score,obj
        return score,obj

    def plan(self,variant='station'):
        d = self.d
        if variant=='static':
            first = datetime.fromisoformat(d.test_start)
            self.fixed_history = self.design((first-EPOCH).total_seconds())
        z = np.full((d.n,2),-np.inf)
        times = np.full_like(z,np.inf)
        model = dict(features=NAMES,groups=[])
        for g,(first,last) in enumerate(SCHEDULE):
            if variant=='all_17':
                first,last = 1,7
            if variant=='all_27':
                first,last = 2,7
            if variant=='stretch':
                last = 7
            group = d.tidal==g
            steps = []
            for stage,k in enumerate((first,last)):
                if stage and variant=='single':
                    break
                score,params = self.stage(k,g,variant)
                t = self.time[k]
                steps.append(params)
                if stage and not g and variant in ('adaptive','adaptive6'):
                    # First reading alone chooses one of two possible recheck times.
                    # Keep an early recheck for rapid rises, wait longer for slow starts.
                    late_k = 7 if variant=='adaptive' else 6
                    slow = self.local[first][:,5] < .12
                    score = np.where(slow,self.stage(late_k,g,variant)[0],score)
                    t = np.where(slow,self.time[late_k],t)
                z[group,stage] = score[group]
                times[group,stage] = t[group]
            model['groups'].append(dict(tidal=bool(g),stages=steps))
        z[~np.isfinite(z[:,0]),1] = -np.inf
        if variant=='single':
            z,times = z[:,:1],times[:,:1]
        return z,times,model


def alarm(d,z,times,budget=.07):
    limits = d.limits(z,'locked',budget)
    when = np.where(z>=np.array(limits)[d.tidal.astype(int),None],times,np.inf).min(axis=1)
    return when,limits


if __name__=='__main__':
    from study import Data
    d = Data()
    s = Stations(d)
    for per in ('prior','main'):
        d.split(per)
        for name in VARIANTS:
            z,t,model = s.plan(name)
            a,h = alarm(d,z,t)
            r = d.metrics(a,d.test)
            print(per,name,*[r[k] for k in ('timely','late','miss','fp','lead10','mean_alarm_timely')])
            if name=='station':
                print(h,d.metrics(a,d.test&d.ok[5]))
