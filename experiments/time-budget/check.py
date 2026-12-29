"""Independent checks on the written CSVs. Run after evaluate.py, without -O."""
from datetime import datetime
from itertools import combinations, product
from collections import Counter
from evaluate import OUT, VERSIONS, verify, read, enough, flexible, matched


def epoch(x):
    return int(datetime.fromisoformat(x).timestamp())


def check_queue(rows,v):
    # Rebuild an FCFS queue using a sorted list of free times (no dispatch code).
    data = read(OUT/'queue.csv')
    alerts = [r for r in read(OUT/'alerts_base.csv') if r['version']==v]
    expected = sorted((epoch(e['wet_utc'])+int(e[v+'_alarm_s']),e['key'])
                      for e in rows.values() if e[v+'_alarm_s'])
    assert expected==[(epoch(r['alarm_utc']),r['key']) for r in alerts]
    for sc in [r for r in data if r['version']==v and r['group']=='all']:
        scenario = sc['scenario']
        notice,review,n = (int(sc[a]) for a in ('notice_s','review_s','people'))
        slots = [0]*n
        hits = []
        if scenario=='extra':
            jobs = [(epoch(r['alarm_utc']),r['key']) for r in read(OUT/'alerts_extra.csv')
                    if r['version']==v]
            assert sorted(jobs)==jobs and [x for x in jobs if x[1] in rows]==expected
        else:
            jobs = expected
        for i,(alarm,key) in enumerate(jobs):
            e = rows.get(key)
            if scenario=='no_fp' and e['positive']=='0':
                continue
            arrival = alarm+notice
            start = max(arrival,slots.pop(0))
            done = start+review
            slots = sorted(slots+[done])
            if not e:
                continue
            remaining = epoch(e['wet_utc'])+int(e['last_low_s'])-done if e['last_low_s'] else None
            ok = remaining is not None and remaining>=300
            if ok:
                hits.append(e)
            if scenario=='base':
                job = alerts[i]
                assert epoch(job['arrive_utc'])==arrival and epoch(job['begin_utc'])==start
                assert epoch(job['done_utc'])==done and int(job['wait_s'])==start-arrival
                assert e[v+'_remaining_s']==job['remaining_s']==('' if remaining is None else str(remaining))
                assert int(e[v+'_kept'])==int(job['kept'])==ok
        for r in data:
            if r['scenario']==scenario and r['version']==v:
                assert int(r['kept'])==sum(in_group(e,r['group']) for e in hits)


def in_group(e,g):
    return g=='all' or (g=='non_tidal' and e['tidal']=='0') or e.get(g)=='1'


def check_scores(rows):
    for r in read(OUT/'comparison.csv'):
        v,mode = r['version'],r['mode']
        col = v+('_alarm_s' if mode=='locked' else '_'+mode+'_s')
        counts = Counter()
        for e in rows.values():
            if not in_group(e,r['group']):
                continue
            s = e[col]
            if e['positive']=='0':
                label = 'fp' if s else 'tn'
            elif not s:
                label = 'miss'
            else:
                label = 'timely' if int(e['last_low_s'])>=int(s)+300 else 'late'
            if mode=='locked':
                assert e[v+'_outcome']==label
            counts[label]+=1
        assert all(counts[k]==int(r[k]) for k in ('timely','late','miss','fp','tn'))


def check_max(rows,v):
    # For this snapshot, exhaustive feasibility after dropping 0, 1 or 2 jobs
    # independently checks the two global maxima without the DP recurrence.
    options = {}
    for r in read(OUT/'scores.csv'):
        e = rows[r['key']]
        if r['version']!=v or not e['last_low_s']:
            continue
        start = epoch(e['wet_utc'])
        a = start+int(r['offset_s'])+60
        b = start+int(e['last_low_s'])-300
        if a+120<=b:
            options.setdefault(e['key'],[]).append((a,e['key'],b))
    expected = next(r for r in read(OUT/'limits.csv') if r['version']==v and r['group']=='all')
    assert len(options)==int(expected['first_fixed'])
    def feasible(schedule):
        done = 0
        for a,key,b in sorted(schedule):
            done = max(done,a)+120
            if done>b:
                return False
        return True
    for mode in ('first_fifo_opt','either_fifo_opt'):
        total = 0
        # A gap of at least 35 minutes isolates independent sets of jobs.
        parts = []
        last = 0
        for opts in sorted(options.values()):
            if opts[0][0]-last>2100:
                parts.append([])
            parts[-1].append(opts[:1] if mode=='first_fifo_opt' else opts)
            last = opts[0][0]
        for batch in parts:
            for n in range(len(batch),max(-1,len(batch)-3),-1):
                if any(feasible(plan) for kept in combinations(batch,n) for plan in product(*kept)):
                    total+=n
                    break
            else:
                raise AssertionError('unexpected batch')
        assert total==int(expected[mode])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    verify()
    assert enough({'low':360},60) and not enough({'low':359},60)
    assert not enough({'low':None},0)
    assert flexible([[(10,'a',130),(140,'a',260)],[(11,'b',131)]])==2
    tied = [dict(key=k,pos=False,looks={'old':[(60,0.5)]}) for k in ('b','a')]
    assert matched(tied,'old',1)=={'a':60,'b':None}
    rows = {r['key']:r for r in read(OUT/'events.csv')}
    assert len(rows)==985
    check_scores(rows)
    for version in VERSIONS:
        check_queue(rows,version)
        check_max(rows,version)
    print('PASS: 985 events, all comparison rows, 9 scenarios x 2 versions x 5 groups, both oracle maxima.')

