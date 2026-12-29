"""Clock vs observation arrivals, trend estimates and non-stationary calibration."""
from bisect import bisect_right
import math
from study import Data, SCHEDULES, fl, key_for, np, save, LogisticRegression, make_pipeline, StandardScaler
from context import calibrate

CLOCK = SCHEDULES + [(2,7),(3,7),(3,8),(4,8)]
ARRIVAL = [(1,), (2,), (3,), (4,), (1,5),(1,7),(2,5),(2,6),(2,7),(3,6),(3,7)]
PENALTIES = {'standard':math.log(2),'equal':0.,'strict':math.log(4)}


def point(t, d, cut, trend):
    if t[-1] <= 0 or max(d)>=4 or cut-t[-1]>180 or d[-1]<=fl.WET:
        return None
    minute = cut/60
    if trend == 'endpoint':
        return d[-1]+(35-minute)*max(0.,(d[-1]-d[0])/(t[-1]/60))
    j = len(t)
    x = [s/60 for s in t[:j]]
    y = d[:j]
    xm = sum(x)/j
    slope = sum((s-xm)*v for s,v in zip(x,y))/sum((s-xm)**2 for s in x)
    if trend=='smooth':
        return y[-1]+(35-minute)*max(0.,slope)
    raise ValueError(trend)


def prepare(data, kind, trend):
    """A scheduled arrival k can only trigger by minute 8, with k distinct new readings."""
    values = {}
    for k in sorted(set(m for sch in (CLOCK if kind=='clock' else ARRIVAL) for m in sch)):
        rows = []
        for r in data.rows:
            if kind=='clock':
                cut = k*60
            else:
                distinct = list(dict.fromkeys(s for s in r['t'] if s<=480))
                cut = distinct[k] if k<len(distinct) else None
            # Use seconds for indexing, including with non-integer minute schedules.
            if cut is None:
                rows.append([np.inf,0.,0.,0.])
                continue
            m = cut/60
            index = bisect_right(r['t'],cut)
            p = point(r['t'][:index],r['d'][:index],cut,trend)
            rows.append([m if p is not None else np.inf, r['t'][index-1]/60, p or 0.,int(r['tidal'])])
        values[k]=np.array(rows)
    return values


def fit_stage(d, v, k, first, export=None):
    t, last = v[k][:,0], v[k][:,1]
    ok = np.isfinite(t)
    if first is not None:
        ok &= last>v[first][:,0]
    fit = d.train & ok & (~d.positive | (np.rint(d.last_low*60)>=np.rint(t*60)+300))
    X = v[k][:,2:]
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    model.fit(X[fit],d.positive[fit])
    if export is not None:
        scaler, reg = model.steps[0][1], model.steps[1][1]
        w = reg.coef_[0] / scaler.scale_
        export.append(dict(k=k, bias=float(reg.intercept_[0]-w@scaler.mean_),
                           depth=float(w[0]), tide=float(w[1]), n_fit=int(sum(fit)),
                           positives=int(sum(fit & d.positive))))
    return np.where(ok,model.decision_function(X),-np.inf)


def cutoffs(d, z):
    return {mode:calibrate(d,z,(2,8) if z.shape[1]==2 else (2,),mode)[1]
            for mode in ['matched','locked','pooled']}


def evaluate(d, z, times):
    c = cutoffs(d,z)
    c['blend'] = np.mean([c['locked'],c['pooled']],axis=0)
    for mode, limits in c.items():
        score = z+d.jitter[:,None] if mode=='matched' else z
        triggers = score>=np.array(limits)[d.tidal.astype(int),None]
        when = np.where(triggers,times,np.inf).min(axis=1)
        # Lead computed in integer seconds for arrival times.
        lead = np.rint(d.last_low*60)-np.rint(when*60)
        met = d.metrics(when,d.test)
        assert met['timely']==np.sum(d.test & d.positive & (lead>=300))
        yield mode, met


def screen():
    data = Data()
    rows = []
    for kind, schedules in [('clock',CLOCK),('arrival',ARRIVAL)]:
        for trend in ['endpoint','smooth']:
            values = prepare(data,kind,trend)
            for per in ('prior','main'):
                data.split(per)
                cache = {}
                for sch in schedules:
                    columns = []
                    times = np.column_stack([values[k][:,0] for k in sch])
                    for j,k in enumerate(sch):
                        key = k,sch[0] if j else None
                        if key not in cache:
                            cache[key] = fit_stage(data,values,*key)
                        columns.append(cache[key])
                    for penalty, value in PENALTIES.items():
                        if len(sch)==1 and penalty!='standard':
                            continue
                        z = np.column_stack(columns)
                        if len(sch)==2:
                            z[:,0] -= value
                        z = np.round(z,8)
                        if kind=='clock' and trend=='endpoint':
                            assert np.array_equal(z,data.plan(sch,penalty=value))
                        for mode, stats in evaluate(data,z,times):
                            rows.append(dict(period=per,policy=key_for(kind+'_'+trend+'_'+penalty,sch),
                                             mode=mode,**stats))
            print(kind,trend,flush=True)
    save('round3',rows)


if __name__=='__main__':
    screen()
