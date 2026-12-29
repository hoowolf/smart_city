"""Produce all tables, exported models, and replay checks from the project's raw files."""
from study import (Data, OUT, NYC, PRODUCT, save, fl, np, json, math, hashlib, sys)
import sklearn
import scipy
import timing
import station
import history_fit as hf
import detector
from collections import defaultdict
from copy import deepcopy

# Fingerprints of (event key, first alarm in integer seconds or '-') in the supplied
# archive's results/events_scored.csv. Only used to verify outputs, never as inputs.
ORIGINAL = {
    'old58':'33fde9c0db828aebfb794ef25a0e74d7df764162a13d99133314c4921e92b5b3',
    'old25':'94a2d784b7589f2e13fa8a3e12f0fa911f756f1f9d06844f1ddf2f94eb1bb971',
    'station':'c2703b3d3a3c2427daba9840a1e6637901a1d48efd309fd22329207c9caec043'}
FOLDS = {
    '2024H2':('2023-07-01','2024-01-01','2024-07-01','2025-01-01'),
    '2025H1':('2024-01-01','2024-07-01','2025-01-01','2025-07-01'),
    '2025H2':('2024-07-01','2025-01-01','2025-07-01','2026-01-01'),
    'prior':fl.PERIODS['prior'], 'main':fl.PERIODS['main']}


def dump(name, obj):
    OUT.mkdir(exist_ok=True)
    (OUT/(name+'.json')).write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n',encoding='utf8')


def classify(d,z,t,limits):
    return np.where(z>=np.array(limits)[d.tidal.astype(int),None],t,np.inf).min(axis=1)


def evaluate_at(d,z,t,mode,mask=None):
    if mask is None:
        mask = d.test
    if mode=='matched121':
        limits = []
        z = z.copy()
        for g,k in enumerate((49,72)):
            sample = mask & ~d.positive & (d.tidal==g)
            neg = np.sort(z[sample].max(axis=1))[::-1]
            if neg[k-1]==neg[k]:
                z[d.tidal==g] += d.jitter[d.tidal==g,None]
                neg = np.sort(z[sample].max(axis=1))[::-1]
            assert np.isfinite(neg[k]) and neg[k-1]>neg[k]
            limits.append((neg[k-1]+neg[k])/2)
        return classify(d,z,t,limits),limits
    if mode=='subset66':
        h = d.limits(z,'matched',.10,mask,False)
    else:
        h = d.limits(z,'matched',int(mode[-2:])/100,mask)
    return classify(d,z+d.jitter[:,None],t,h),h


def policies(d,s,arrivals):
    policies = {}
    for name,sch,family in [('old58',(5,8),'base'),('old25',(2,5),'base'),('once5',(5,),'base'),
                            ('shape25',(2,5),'shape'),('clock26',(2,6),'base'),
                            ('clock28',(2,8),'base'),('once4',(4,),'shape')]:
        z = d.plan(sch,family,extended=(name=='once4'))
        t = np.broadcast_to(np.array(sch),z.shape)
        a,c = d.alarm(z,sch,'locked')
        if name=='old58' and d.period=='main':
            a,c = d.alarm(d.product(),sch,'product')
        policies[name] = (z,t,a,c)
    sch = (1,7)
    steps = []
    t = np.column_stack([arrivals[k][:,0] for k in sch])
    z = np.column_stack([timing.fit_stage(d,arrivals,k,sch[0] if j else None,steps)
                         for j,k in enumerate(sch)])
    z[:,0] -= math.log(2)
    z = np.round(z,8)
    cuts = timing.cutoffs(d,z)
    c = np.mean([cuts['locked'],cuts['pooled']],axis=0).tolist()
    policies['simple17'] = z,t,classify(d,z,t,c),c
    if d.period=='main':
        dump('candidate',dict(stages=steps,thresholds=c,max_seconds=480,penalty=math.log(2),
                              method='OLS rise, first and seventh new readings, blended cutoffs'))
    for name in hf.VARIANTS if d.period in fl.PERIODS else ('station','single','shared'):
        z,t,model = s.plan(name)
        a,c = hf.alarm(d,z,t)
        policies[name] = z,t,a,c
        if name=='station' and d.period=='main':
            for group,h in zip(model['groups'],c):
                group['cutoff']=h
            dump('station_model',model)
        if name in ('station','shared','mixed'):
            offsets = (-.7,-.35,.35,.7) if d.period in fl.PERIODS else ((-.7,) if name=='shared' else ())
            for offset in offsets:
                u = z.copy()
                u[:,0] += offset
                shifted,limits = hf.alarm(d,u,t)
                policies[name+f'{offset:+.2f}'] = u,t,shifted,limits
                if name=='shared' and offset==-.7 and d.period=='main':
                    # The tide flag is fixed per group, so fold its weight into the intercept.
                    model = deepcopy(model)
                    for g,group in enumerate(model['groups']):
                        group['cutoff'] = limits[g]
                        for j,step in enumerate(group['stages']):
                            step['bias'] += g*step['weights'].pop() + (0 if j else offset)
                    dump('conservative_model',model)
    return policies


def seconds(a):
    return np.rint(a*60)


def paired(d,mask,a,b):
    good = d.positive & (seconds(d.last_low)-seconds(a)>=300) & mask
    old = d.positive & (seconds(d.last_low)-seconds(b)>=300) & mask
    both = good & old
    diff = (seconds(b[both])-seconds(a[both]))/60
    return dict(both=int(sum(both)),gained=int(sum(good & ~old)),lost=int(sum(old & ~good)),
                earlier=int(sum(diff>0)),later=int(sum(diff<0)),same=int(sum(diff==0)),
                mean_earlier=round(float(diff.mean()),5) if len(diff) else None,
                median_earlier=round(float(np.median(diff)),5) if len(diff) else None)


def bootstrap(d,mask,name,a,b,tables):
    rows = []
    for block in np.unique(d.block[mask]):
        m = mask & (d.block==block)
        new,old = d.metrics(a,m),d.metrics(b,m)
        rows.append([new['pos'],new['n']-new['pos'],new['timely']-old['timely'],new['fp']-old['fp']])
        tables['blocks'].append(dict(period=d.period,policy=name,block=block,first=d.date[m][0],
            last=d.date[m][-1],n=new['n'],pos=new['pos'],new=new['timely'],old=old['timely'],
            change=rows[-1][2],fp_change=rows[-1][3]))
    matrix = np.array(rows)
    idx = np.random.default_rng(20261228).integers(0,len(rows),size=(10000,len(rows)))
    sampled = matrix[idx].sum(axis=1)
    sampled = sampled[(sampled[:,:2]>0).all(axis=1)]
    low,high = np.quantile(100*sampled[:,2:]/sampled[:,:2],[.025,.975],axis=0)
    omit = matrix[:,2].sum()-matrix[:,2]
    tables['intervals'].append(dict(period=d.period,policy=name,mode='historical',draws=len(sampled),
        recall_low_pp=low[0],recall_high_pp=high[0],fpr_low_pp=low[1],fpr_high_pp=high[1],
        omit_min=omit.min(),omit_max=omit.max(),omit_largest=omit[np.argmax(matrix[:,:2].sum(axis=1))]))


def matched_bootstrap(d,plans,tables):
    # For each resample re-rank negatives by the maximum legal stage score.
    # A positive succeeds if its highest score among timely stages passes that cutoff.
    idx = np.flatnonzero(d.test)
    blocks, inv = np.unique(d.block[idx],return_inverse=True)
    rng = np.random.default_rng(20261228)
    B = len(blocks)
    weights = rng.multinomial(B,np.ones(B)/B,size=3000)[:,inv]
    positive = d.positive[idx]
    sizes = weights[:,positive].sum(axis=1)
    valid = sizes>0
    results = {}
    for name in ('old58','station','simple17','shape25','shared-0.70'):
        z,t,_,_ = plans[name]
        score = z[idx]+d.jitter[idx,None]
        useful = seconds(d.last_low[idx,None])-seconds(t[idx])>=300
        high = score.max(axis=1)
        ready = np.where(useful,score,-np.inf).max(axis=1)
        total = np.zeros(len(weights))
        for g in (0,1):
            pos = np.flatnonzero(positive & (d.tidal[idx]==g))
            neg = np.flatnonzero(~positive & (d.tidal[idx]==g))
            order = neg[np.argsort(-high[neg])]
            cum = weights[:,order].cumsum(axis=1)
            budget = cum[:,-1]//10
            boundary = np.argmax(cum>=budget[:,None],axis=1)
            h = high[order[boundary]]
            valid &= (cum[:,-1]>0) & ((budget==0)|np.isfinite(h))
            h = np.where(budget==0,np.inf,h)
            total += ((ready[pos][None,:]>=h[:,None])*weights[:,pos]).sum(axis=1)
        results[name] = total
    for name in list(results)[1:]:
        change = 100*(results[name]-results['old58'])[valid]/sizes[valid]
        low,high = np.quantile(change,[.025,.975])
        tables['intervals'].append(dict(period=d.period,policy=name,mode='matched10',draws=int(sum(valid)),
            recall_low_pp=low,recall_high_pp=high,fpr_low_pp=0,fpr_high_pp=0,
            omit_min=None,omit_max=None,omit_largest=None))


def detail(d,actions,tables):
    for i in np.flatnonzero(d.test):
        row = d.rows[i]
        item = dict(key=d.key[i],period=d.period,block=d.block[i],tidal=int(d.tidal[i]),
                    positive=int(d.positive[i]),eligible5=int(d.ok[5][i]),
                    cross_s=None if row['cross'] is None else round(row['cross']*60),
                    last_low_s=round(d.last_low[i]*60) if d.last_low[i]>=0 else None)
        for name,a in actions.items():
            sec = round(a[i]*60) if np.isfinite(a[i]) else None
            if d.positive[i]:
                label = 'miss' if sec is None else ('timely' if round(d.last_low[i]*60)-sec>=300 else 'late')
            else:
                label = 'tn' if sec is None else 'fp'
            item[name+'_s'],item[name+'_outcome'] = sec,label
        tables['decisions'].append(item)


def verify(d,s,plans):
    result = {}
    # Derive the original product sample from all 3,581 records. Do not assume
    # that its membership equals the common sample intersected with look-5.
    from prospective.scoring import window, support, look
    eligible = set()
    for r in fl.records(NYC/'events.csv'):
        start = fl.datetime.strptime(r['Flood Start Datetime (GMT)'],fl.FMT)
        if start.date().isoformat()<d.test_start:
            continue
        series = window(r)
        if series and support(*series,5) and look(*series,5)[0] is not None:
            eligible.add(r['Sensor ID']+'|'+start.isoformat())
    assert len(eligible)==859 and eligible==set(d.key[d.test & d.ok[5]])
    for name,expected in ORIGINAL.items():
        a = plans[name][2]
        keys = sorted(d.key[i]+';'+(str(round(a[i]*60)) if np.isfinite(a[i]) else '-')
                      for i in np.flatnonzero(d.test))
        value = hashlib.sha256('\n'.join(keys).encode()).hexdigest()
        assert value==expected,(name,value)
        result[name]=value
    # Verify archived single and double look results at event level.
    ix = {d.key[i]:i for i in np.flatnonzero(d.test)}
    archived = fl.records(NYC/'result/decisions.csv')
    n = 0
    for code,sch in fl.SCHEDULES.items():
        when,_ = d.alarm(d.plan(sch),sch,'matched')
        for row in archived:
            if row['period']=='main' and row['mode']=='matched' and row['policy']==code:
                assert when[ix[row['key']]]==float(row['time'] or 'inf')
                n += 1
    assert n==3940
    station_model = json.loads(station.MODEL.read_text())
    strict_model = json.loads((OUT/'conservative_model.json').read_text())
    simple_model = json.loads(detector.MODEL.read_text())
    checks = 0
    for i in ix.values():
        r = d.rows[i]
        s_id = s.sensors[i]
        readings = list(zip(r['t'],r['d']))
        current = s.anchor[r['key']]
        # Replay every truncated prefix up to and including the last possible look.
        for count in range(1,min(12,len(readings))+1):
            prefix = readings[:count]
            new = station.decide(prefix,r['tidal'],s.height[s_id],current,s.history[s_id],station_model)
            strict = station.decide(prefix,r['tidal'],s.height[s_id],current,s.history[s_id],strict_model)
            simple = detector.decide(prefix,r['tidal'],simple_model)
            for name,value in [('station',new),('shared-0.70',strict),
                               ('simple17',simple['alarm_seconds'] if simple else None)]:
                prediction = seconds(plans[name][2][i])
                assert value==(prediction if prediction<=prefix[-1][0] else None),(name,r['key'],count)
                checks += 1
    return dict(archive_hashes=result,baseline_checks=n,prefix_checks=checks,product_keys=len(eligible))


def run():
    d = Data()
    s = hf.Stations(d)
    arrivals = timing.prepare(d,'arrival','smooth')
    tables = defaultdict(list)
    metadata = dict(sources=d.hashes,excluded=d.excluded,cohort=d.n,
                    python=sys.version.split()[0],numpy=np.__version__,scipy=scipy.__version__,
                    sklearn=sklearn.__version__,folds=FOLDS)
    for period,bounds in FOLDS.items():
        d.split(period,bounds)
        assert max(s.anchor[k] for k in d.key[d.extended])+2100 < min(s.anchor[k] for k in d.key[d.valid])
        assert max(s.anchor[k] for k in d.key[d.valid])+2100 < min(s.anchor[k] for k in d.key[d.test])
        plans = policies(d,s,arrivals)
        if period=='main':
            metadata.update(verify(d,s,plans))
        for mode in ['historical','matched05','matched10','matched15']+(['matched121','subset66'] if period=='main' else []):
            scope = d.test & d.ok[5] if mode=='subset66' else d.test
            actions = {}
            for name,(z,t,a,cut) in plans.items():
                if mode!='historical':
                    a,cut = evaluate_at(d,z,t,mode,scope)
                actions[name]=a
                tables['thresholds'].append(dict(period=period,mode=mode,policy=name,non_tidal=cut[0],tidal=cut[1]))
                met = d.metrics(a,scope)
                tables['metrics'].append(dict(period=period,mode=mode,policy=name,**met))
                if mode in ('matched121','subset66'):
                    assert met['fp']==(121 if mode=='matched121' else 66)
                if period in fl.PERIODS and name in ('station','old58','old25','simple17','single','shared-0.70','shared'):
                    for group,g in [('non_tidal',~d.tidal),('tidal',d.tidal),('eligible5',d.ok[5])]:
                        tables['groups'].append(dict(period=period,mode=mode,policy=name,group=group,
                                                     **d.metrics(a,scope & g)))
                    for extra in (0,30,60):
                        good = scope & d.positive & (seconds(d.last_low)-seconds(a)>=300+extra)
                        tables['delays'].append(dict(period=period,mode=mode,policy=name,
                                                      extra_seconds=extra,timely=int(sum(good))))
            for name in ('station','simple17','single','shared','shared-0.70'):
                if name not in actions:
                    continue
                tables['paired'].append(dict(period=period,mode=mode,policy=name,
                    **paired(d,scope,actions[name],actions['old58'])))
            if mode=='historical' and period in fl.PERIODS:
                detail(d,{k:actions[k] for k in ('old58','old25','station','simple17','single','shared-0.70','static')},tables)
                for name in ('station','simple17','shape25','shared-0.70'):
                    bootstrap(d,scope,name,actions[name],actions['old58'],tables)
        if period in fl.PERIODS:
            matched_bootstrap(d,plans,tables)
        print(period,'verified',flush=True)
    for name,rows in tables.items():
        save(name,rows)
    dump('audit',metadata)


if __name__=='__main__':
    run()
