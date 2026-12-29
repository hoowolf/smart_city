"""Read-only inference and counterfactual dispatch audit. Python 3.10+, stdlib."""
import csv
from collections import defaultdict
from itertools import product
from datetime import datetime, timezone
import hashlib
import heapq
import json
from pathlib import Path
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / 'experiments/early-decision'
NYC = ROOT / 'nyc'
LOCK = HERE / 'freeze.json'
OUT = HERE / 'results'
VERSIONS = ('old','new')
SCENARIOS = {
    'base': (60,120,1), 'two': (60,120,2), 'four': (60,120,4),
    'short': (60,60,1), 'long': (60,180,1), 'instant': (0,120,1),
    'slow': (120,120,1), 'no_fp': (60,120,1), 'extra': (60,120,1)
}


def verify():
    assert hashlib.sha256(LOCK.read_bytes()).hexdigest() == '48ae42ed68778dc9b08a49be67170e1a855483371dfb662cc63fe06679fc8cba'
    frozen = json.loads(LOCK.read_text(encoding='utf8'))
    for name, digest in frozen['sha256'].items():
        raw = (ROOT / name).read_bytes()
        # Accommodate Git newline conversion in text files only.
        if not name.endswith('.csv'):
            raw_lf = raw.replace(b'\r\n', b'\n')
            possible = [raw,raw_lf,raw_lf.replace(b'\n', b'\r\n')]
        else:
            possible = [raw]
        assert any(hashlib.sha256(x).hexdigest()==digest for x in possible), name
    assert frozen['old']==json.loads((NYC/'model.json').read_text(encoding='utf8'))
    assert frozen['new']==json.loads((ARCHIVE/'results/station_model.json').read_text(encoding='utf8'))
    return frozen


def read(path):
    with path.open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def save(name,rows):
    OUT.mkdir(exist_ok=True)
    with (OUT/(name+'.csv')).open('w',encoding='utf8',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def utc(s):
    return datetime.fromtimestamp(s,timezone.utc).isoformat()


def first_pass(stages,cut):
    return next((s for s,z in stages if z>=cut),None)


def infer(t,d,g,height,start,past,model,scoring,station):
    # Generate all reachable scores conditional on no prior alarm, for diagnostics only.
    old, new = model['old'], model['new']
    a,b = [scoring.look(t,d,m)[0] for m in (5,8)]
    looks = {'old':[], 'new':[]}
    if a:
        looks['old'].append((300,scoring.score(old,0,a[0],g)))
        if b and b[1]>300:
            looks['old'].append((480,scoring.score(old,1,b[0],g)))
    hist = station.memory(past,start,height)
    group = new['groups'][int(g)]
    assert group['tidal']==g and new['features']==station.NAMES
    for step in group['stages']:
        k = step['k']
        x = station.curve(t,d,k)
        if x is None:
            break
        z = step['bias']+sum(w*f for w,f in zip(step['weights'],x+hist,strict=True))
        looks['new'].append((t[k],z))
    m = scoring.alarm(old,a,b,g)
    alarms = dict(old=None if m is None else 60*m,
                  new=station.decide(list(zip(t,d)),g,height,start,past,new))
    assert alarms['old']==first_pass(looks['old'],old['cutoffs'][int(g)])
    assert alarms['new']==first_pass(looks['new'],group['cutoff'])
    return looks, alarms


def replay():
    model = verify()
    sys.path[:0] = [str(ARCHIVE),str(NYC/'prospective')]
    import station, scoring
    sites = {r['Sensor ID']:r for r in read(NYC/'sites.csv')}
    past = defaultdict(list)
    fast = set()
    events = []
    records = read(NYC/'events.csv')
    for r in records:
        dt = datetime.strptime(r['Flood Start Datetime (GMT)'],'%m/%d/%Y %I:%M:%S %p')
        site = r['Sensor ID']
        key = site+'|'+dt.isoformat()
        g = sites[site]['Tidally Influenced']=='Yes'
        t,d = scoring.window(r)
        first = next(i for i,v in enumerate(json.loads(r[scoring.DEPTH])) if v>station.WET)
        wet = int(dt.replace(tzinfo=timezone.utc).timestamp()) + json.loads(r[scoring.TIME])[first]
        past[site].append((wet,station.past_peak(t,d)))
        support = [s for s in t if s<=2100]+[min(2100,t[-1])]
        ok = (t[-1]>=2100 or d[-1]==0) and all(b-a<=300 for a,b in zip(support,support[1:]))
        j = next((i for i,(s,x) in enumerate(zip(t,d)) if s<=2100 and x>=4),None)
        cross = t[j] if ok and j is not None else None
        low = t[j-1] if ok and j else None
        if dt.year<2026 and not g and cross is not None and cross<=600:
            fast.add(site)
        if datetime(2026,7,1)<=dt<datetime(2027,1,1):
            events.append(dict(key=key,site=site,tidal=g,wet=wet,ok=ok,cross=cross,
                               low=low,pos=cross is not None,t=t,d=d))
    events.sort(key=lambda r:(r['wet'],r['key']))
    for e in events:
        s = e['site']
        h = float(sites[s]['Sensor Ground Height Above Local Low Point (inches)'] or 0)
        prior = [(a,b) for a,b in past[s] if a<=e['wet']-86400]
        e['historic_fast'] = s in fast
        e['fast_event'] = not e['tidal'] and e['pos'] and e['cross']<=600
        e['looks'],e['locked'] = infer(e.pop('t'),e.pop('d'),e['tidal'],h,e['wet'],prior,
                                      model,scoring,station)
    # The archive is consulted only after all predictions are made.
    ref = {r['key']:r for r in read(ARCHIVE/'results/decisions.csv') if r['period']=='main'}
    cohort = [e for e in events if e['ok']]
    assert len(cohort)==len(ref)==985 and set(ref)=={e['key'] for e in cohort}
    assert len(set(e['key'] for e in events))==len(events)
    for e in cohort:
        r = ref[e['key']]
        e['block'] = r['block']
        assert int(r['tidal'])==e['tidal'] and int(r['positive'])==e['pos']
        for k,value in [('cross_s',e['cross']),('last_low_s',e['low']),
                        ('old58_s',e['locked']['old']),('station_s',e['locked']['new'])]:
            assert (int(r[k]) if r[k] else None)==value,(e['key'],k,value,r[k])
    return cohort,events


def slices(rows):
    return dict(all=rows,tidal=[e for e in rows if e['tidal']],
                non_tidal=[e for e in rows if not e['tidal']],
                historic_fast=[e for e in rows if e['historic_fast']],
                fast_event=[e for e in rows if e['fast_event']])


def matched(rows,v,budget,midpoint=False):
    # Event key resolves score ties. No labels in inference or in queue ordering.
    ranks = sorted((-max(z for s,z in e['looks'][v]),e['key'])
                   for e in rows if not e['pos'] and e['looks'][v])
    assert 0<=budget<=len(ranks)
    bound = ranks[budget-1] if budget else (-float('inf'),'')
    if midpoint:
        # Replicate the previous report separately from the prespecified rank rule.
        assert 0<budget<len(ranks) and ranks[budget][0]>bound[0]
        bound = ((bound[0]+ranks[budget][0])/2,'')
    alarms = {e['key']:next((s for s,z in e['looks'][v] if (-z,e['key'])<=bound),None)
              for e in rows}
    assert sum(alarms[e['key']] is not None and not e['pos'] for e in rows)==budget
    return alarms


def enough(e,sec):
    return sec is not None and e['low'] is not None and e['low']-sec>=300


def outcome(e,sec):
    if not e['pos']:
        return 'fp' if sec is not None else 'tn'
    if sec is None:
        return 'miss'
    return 'timely' if enough(e,sec) else 'late'


def counts(rows,v,mode='locked'):
    y = [outcome(e,e[mode][v]) for e in rows]
    p = sum(e['pos'] for e in rows)
    result = {c:y.count(c) for c in ('timely','late','miss','fp','tn')}
    assert result['timely']+result['late']+result['miss']==p
    return dict(n=len(rows),positive=p,negative=len(rows)-p,**result)


def comparison(groups):
    result = []
    for mode in ('locked','equal121','equal68','fast_only','midpoint121'):
        for v in VERSIONS:
            if mode!='locked':
                names = ['historic_fast'] if mode=='fast_only' else ['non_tidal','tidal']
                for name in names:
                    rows = groups[name]
                    old = counts(rows,'old')
                    k = old['negative']//10 if mode=='equal68' else old['fp']
                    alarms = matched(rows,v,k,mode=='midpoint121')
                    for e in rows:
                        e.setdefault(mode,{})[v] = alarms[e['key']]
            for name,rows in groups.items():
                if mode=='fast_only' and name!='historic_fast':
                    continue
                result.append(dict(mode=mode,version=v,group=name,**counts(rows,v,mode)))
    return result

def dispatch(events,v,scenario):
    notice,review,n = SCENARIOS[scenario]
    servers = [(0,i) for i in range(1,n+1)]
    jobs = []
    for e in events:
        if not e['ok'] and scenario!='extra':
            continue
        s = e['locked'][v]
        if s is None or (scenario=='no_fp' and not e['pos']):
            continue
        jobs.append((e['wet']+s+notice,e['key'],e))
    results = {}
    for arrival,key,e in sorted(jobs):
        ready,person = heapq.heappop(servers)
        begin = max(ready,arrival)
        done = begin+review
        heapq.heappush(servers,(done,person))
        lead = None if e['low'] is None else e['wet']+e['low']-done
        results[key] = dict(key=key,version=v,tidal=int(e['tidal']),
            alarm_type=outcome(e,e['locked'][v]) if e['ok'] else 'unverified',
            alarm_utc=utc(arrival-notice),arrive_utc=utc(arrival),worker=person,
            begin_utc=utc(begin),done_utc=utc(done),wait_s=begin-arrival,
            remaining_s=lead,kept=int(lead is not None and lead>=300))
    return results


def kept(q,e):
    return q.get(e['key'],{}).get('kept',0)


def paired(rows,qs):
    old = {e['key'] for e in rows if kept(qs['old'],e)}
    new = {e['key'] for e in rows if kept(qs['new'],e)}
    return dict(both=len(old & new),gained=len(new-old),lost=len(old-new),
                net=len(new)-len(old))


def summarize(rows,v,sc,q):
    notice,review,n = SCENARIOS[sc]
    jobs = [q[e['key']] for e in rows if e['key'] in q]
    waits = sorted(j['wait_s'] for j in jobs)
    fp = sum(j['alarm_type']=='fp' for j in jobs)
    def before(delay):
        return sum(enough(e,e['locked'][v]+delay) for e in rows
                   if e['locked'][v] is not None)
    return dict(positive=sum(e['pos'] for e in rows),alerts=len(jobs),fp=fp,
                review_min=len(jobs)*review//60,fp_min=fp*review//60,
                waited=sum(x>0 for x in waits),
                mean_wait_s=round(mean(waits),3) if waits else None,
                p95_wait_s=waits[(95*len(waits)-1)//100] if waits else None,
                max_wait_s=max(waits,default=None),raw=before(0),delivered=before(notice),
                no_wait=before(notice+review),kept=sum(j['kept'] for j in jobs))


def pair_minutes(rows,qs,scope):
    pairs = [e for e in rows if e['pos'] and all(e['key'] in qs[v] for v in VERSIONS)]
    if scope=='both_timely':
        pairs = [e for e in pairs if all(enough(e,e['locked'][v]) for v in VERSIONS)]
    if not pairs:
        return None
    raw = [e['locked']['old']-e['locked']['new'] for e in pairs]
    after = {v:[qs[v][e['key']]['remaining_s'] for e in pairs] for v in VERSIONS}
    delta = [b-a for a,b in zip(after['old'],after['new'])]
    def avg(x):
        return round(mean(x),3)
    return dict(scope=scope,n=len(pairs),avg_earlier_s=avg(raw),median_earlier_s=median(raw),
                old_remaining_s=avg(after['old']),new_remaining_s=avg(after['new']),
                extra_wait_s=avg([x-y for x,y in zip(raw,delta)]),
                avg_gain_s=avg(delta),median_gain_s=median(delta),more=sum(x>0 for x in delta),
                same=delta.count(0),less=sum(x<0 for x in delta))


def earliest(e,v):
    return e['looks'][v][0][0] if e['looks'][v] else None


def optimal(jobs,duration):
    # Earliest possible finish for each completed count in arrival order.
    finish = [0]
    for release,key,deadline in sorted(jobs):
        for k in range(len(finish)-1,-1,-1):
            done = max(finish[k],release)+duration
            if done<=deadline:
                if k+1==len(finish):
                    finish.append(done)
                else:
                    finish[k+1] = min(finish[k+1],done)
    return len(finish)-1


def flexible(choices):
    """Exact FCFS optimum if an oracle may choose either legal alarm per event.

    Split at gaps where every previous deadline has passed. Within a component
    enumerate stage choices, letting optimal() skip any subset of the events.
    """
    components = []
    end = 0
    for options in sorted(choices):
        if options[0][0]>=end:
            components.append([])
        components[-1].append(options)
        end = max(end,options[0][2])
    return sum(max(optimal(jobs,120) for jobs in product(*component))
               for component in components)


def ceiling(rows,v):
    p = [e for e in rows if e['pos']]
    valid = [e for e in p if earliest(e,v) is not None]
    jobs = [(e['wet']+earliest(e,v)+60,e['key'],e['wet']+e['low']-300) for e in valid]
    options = [[(e['wet']+s+60,e['key'],e['wet']+e['low']-300)
                for s,z in e['looks'][v] if enough(e,s+180)] for e in valid]
    return dict(positive=len(p),wet_now=sum(enough(e,0) for e in p),
                wet_fixed=sum(enough(e,180) for e in p),legal=len(valid),
                first_raw=sum(enough(e,earliest(e,v)) for e in valid),
                first_fixed=sum(enough(e,earliest(e,v)+180) for e in valid),
                first_fifo_opt=optimal(jobs,120),either_fifo_opt=flexible([x for x in options if x]))


def detail(e,qs,nofp):
    r = dict(key=e['key'],wet_utc=utc(e['wet']),block=e['block'],tidal=int(e['tidal']),
             historic_fast=int(e['historic_fast']),fast_event=int(e['fast_event']),
             positive=int(e['pos']),cross_s=e['cross'],last_low_s=e['low'])
    for v in VERSIONS:
        s = e['locked'][v]
        j = qs[v].get(e['key'],{})
        r.update({v+'_'+k:value for k,value in dict(
            first_legal_s=earliest(e,v),alarm_s=s,outcome=outcome(e,s),
            equal121_s=e['equal121'][v],equal68_s=e['equal68'][v],
            midpoint121_s=e['midpoint121'][v],
            fast_only_s=e.get('fast_only',{}).get(v),
            raw_s=e['low']-s if e['low'] is not None and s is not None else None,
            wait_s=j.get('wait_s'),remaining_s=j.get('remaining_s'),kept=kept(qs[v],e),
            kept_no_fp=kept(nofp[v],e)).items()})
    return r


def main():
    rows,events = replay()
    groups = slices(rows)
    scores = comparison(groups)
    save('comparison',scores)
    save('scores',[dict(key=e['key'],version=v,stage=i,offset_s=s,score=z)
                   for e in rows for v in VERSIONS
                   for i,(s,z) in enumerate(e['looks'][v],1)])
    all_q = {sc:{v:dispatch(events,v,sc) for v in VERSIONS} for sc in SCENARIOS}
    base = all_q['base']
    save('events',[detail(e,base,all_q['no_fp']) for e in rows])
    for sc in ('base','extra'):
        save('alerts_'+sc,[j for q in all_q[sc].values() for j in q.values()])
    scenario_rows,changes,limits,times = [],[],[],[]
    for name,sample in groups.items():
        for sc,qs in all_q.items():
            changes.append(dict(group=name,scenario=sc,**paired(sample,qs)))
            a,b,c = SCENARIOS[sc]
            for v,q in qs.items():
                scenario_rows.append(dict(group=name,scenario=sc,version=v,
                    notice_s=a,review_s=b,people=c,**summarize(sample,v,sc,q)))
        for v in VERSIONS:
            limits.append(dict(group=name,version=v,**ceiling(sample,v)))
        for scope in ('both_alerted','both_timely'):
            entry = pair_minutes(sample,base,scope)
            if entry:
                times.append(dict(group=name,**entry))
    for label,items in [('queue',scenario_rows),('paired',changes),('limits',limits),('minutes',times)]:
        save(label,items)
    stations = []
    for site in sorted({e['site'] for e in rows}):
        r = [e for e in rows if e['site']==site]
        for v in VERSIONS:
            stations.append(dict(sensor=site,tidal=int(r[0]['tidal']),
                historic_fast=int(r[0]['historic_fast']),version=v,**counts(r,v),
                kept=sum(kept(base[v],e) for e in r)))
    save('stations',stations)
    blocks = []
    for block in sorted({e['block'] for e in rows}):
        sample = [e for e in rows if e['block']==block]
        blocks.append(dict(block=block,first_utc=utc(sample[0]['wet']),n=len(sample),
            positive=sum(e['pos'] for e in sample),
            old=sum(kept(base['old'],e) for e in sample),
            new=sum(kept(base['new'],e) for e in sample),**paired(sample,base)))
    save('blocks',blocks)
    print(len(rows),'verified of',len(events),'late-period events. All frozen alarms match archive.')
    for v in VERSIONS:
        print(v,summarize(rows,v,'base',base[v]),ceiling(rows,v))


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Run without -O to retain integrity checks')
    main()

