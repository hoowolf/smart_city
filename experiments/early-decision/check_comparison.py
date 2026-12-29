"""Recount all historical outcomes from alarm times, independently of model fitting."""
import csv
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent / 'comparison'


def read(name):
    with (ROOT / (name + '.csv')).open(encoding='utf8', newline='') as f:
        return list(csv.DictReader(f))


def outcome(event, name):
    sec = event[name+'_s']
    if event['positive'] == '0':
        return 'fp' if sec else 'tn'
    if not sec:
        return 'miss'
    assert int(sec) < int(event['cross_s'])
    return 'timely' if int(event['last_low_s']) - int(sec) >= 300 else 'late'


def check(row, events):
    name = row['policy']
    counts = Counter()
    for event in events:
        label = outcome(event, name)
        assert label == event[name+'_outcome'], (name, event['key'])
        counts[label] += 1
    assert len(events) == int(row['n'])
    assert counts['tn'] + counts['fp'] == len(events) - int(row['pos'])
    for label in ('timely', 'late', 'miss', 'fp'):
        assert counts[label] == int(row[label]), (name, label)


def main():
    events = read('decisions')
    assert len(events) == len({e['key'] for e in events}) == 2456
    metrics = read('metrics')
    assert len(metrics) == 5 * 21 + 6 * 20
    total = 0
    for row in metrics:
        cohort = [e for e in events if e['period'] == row['period']]
        if row['mode'] == 'historical':
            check(row, cohort)
            total += len(cohort)
        else:
            assert row['mode'] in ('matched10', 'matched121')
            budget = sum(sum(e['positive']=='0' and e['tidal']==g for e in cohort)//10 for g in '01')
            assert int(row['fp']) == (budget if row['mode']=='matched10' else 121)
    primary = [e for e in events if e['period']=='main']
    assert len(primary) == 985 and len({e['block'] for e in primary}) == 18
    groups = read('groups')
    assert len(groups) == 3 * 21
    for row in groups:
        group = row['group']
        key = 'eligible5' if group == 'eligible5' else 'tidal'
        value = '0' if group == 'non_tidal' else '1'
        check(row, [e for e in primary if e[key] == value])
    extra = Counter(e['station_outcome'] for e in primary
                    if e['station_s'] and not e['single_fixed_s'])
    assert extra == {'timely': 28, 'late': 6, 'fp': 16}
    print(total, 'event outcomes verified, plus 63 subgroup rows. Recheck additions:', dict(extra))


if __name__ == '__main__':
    main()
