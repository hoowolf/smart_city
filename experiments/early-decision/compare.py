"""Controlled FloodNet comparisons. Run from the repository root with -X utf8."""
from collections import defaultdict
import csv
import json
import sys

from study import Data, HERE, OUT, np, save
from evaluate import FOLDS, classify, evaluate_at, paired, detail, bootstrap
from history_fit import Stations, SCHEDULE, logistic, alarm
from station import NAMES
import scipy
import sklearn
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

DEST = HERE / 'comparison'
DROP = {
    'no_trend': NAMES[2:7],
    'no_height': ['height'],
    'no_recent': ['recent_fraction'],
    'no_long': ['log_count', 'upgrade_fraction', 'peak_mean'],
}
VARIANTS = ('station', 'single', 'no_history', 'no_repeat', 'static', 'shared',
            'no_fast', 'same_train', 'all_27')


def alternative(d, s, name):
    """Same rows, eligible stages and schedule as station. Only change the scorer or columns."""
    z = np.full((d.n, 2), -np.inf)
    t = np.full_like(z, np.inf)
    columns = [i for i, col in enumerate(NAMES) if col not in DROP.get(name, [])]
    for group, schedule in enumerate(SCHEDULE):
        for j, k in enumerate(schedule):
            ok = (d.tidal == group) & np.isfinite(s.time[k])
            train = d.extended & ok
            x = np.column_stack([s.local[k], s.hist])[:, columns]
            y = d.positive[train]
            if name == 'depth':
                score = x[ok, 0]  # log of the latest depth
            elif name in DROP:
                w = logistic(x[train], y.astype(float))
                score = x[ok] @ w[1:] + w[0]
            else:
                if name == 'rf':
                    clf = RandomForestClassifier(n_estimators=200, min_samples_leaf=10,
                                                 random_state=42, n_jobs=1)
                elif name == 'hgb':
                    clf = HistGradientBoostingClassifier(max_iter=100, learning_rate=.05,
                        max_leaf_nodes=7, min_samples_leaf=10, l2_regularization=1.,
                        early_stopping=False, random_state=42)
                else:
                    raise ValueError(name)
                clf.fit(x[train], y)
                score = clf.predict_proba(x[ok])[:, 1]
            z[ok, j], t[ok, j] = score, s.time[k][ok]
    z[~np.isfinite(z[:, 0]), 1] = -np.inf
    return z, t


def plans(d, s):
    result = {}
    for name, schedule in [('old58', (5, 8)), ('old25', (2, 5))]:
        product = name == 'old58' and d.period == 'main'
        z = d.product() if product else d.plan(schedule)
        a, c = d.alarm(z, schedule, 'product' if product else 'locked')
        result[name] = z, np.broadcast_to(schedule, z.shape), a, c
    for name in VARIANTS:
        z, t, _ = s.plan(name)
        result[name] = z, t, *alarm(d, z, t)
    # Follow-up 2 x 2 comparison of history and a second decision.
    z, t, _, _ = result['no_history']
    z, t = z[:, :1], t[:, :1]
    result['single_no_history'] = z, t, *alarm(d, z, t)
    for name in ('depth', 'rf', 'hgb', *DROP):
        z, t = alternative(d, s, name)
        assert np.array_equal(np.isfinite(z), np.isfinite(result['station'][0]))
        result[name] = z, t, *alarm(d, z, t)
    z, t, _, _ = result['shared']
    adjusted = z.copy()
    adjusted[:, 0] -= .70
    result['shared-0.70'] = adjusted, t, *alarm(d, adjusted, t)
    z, t, _, _ = result['single']
    c = result['station'][3]
    result['single_fixed'] = z, t, classify(d, z, t, c), c
    return result


def read(path):
    with path.open(encoding='utf8', newline='') as file:
        return list(csv.DictReader(file))


def audit(tables):
    old = {(r['period'], r['mode'], r['policy']): r for r in read(OUT/'metrics.csv')}
    checked = 0
    for r in tables['metrics']:
        key = r['period'], r['mode'], r['policy']
        if key in old:
            assert all(r[k] == int(old[key][k]) for k in ('n','pos','timely','late','miss','fp')), key
            checked += 1
    archived = {r['key']: r for r in read(OUT/'decisions.csv')}
    count = 0
    assert len(set(r['key'] for r in tables['decisions'])) == len(tables['decisions'])
    for r in tables['decisions']:
        if r['key'] in archived:
            for col, val in archived[r['key']].items():
                if col in r and col.endswith(('_s', '_outcome')):
                    assert val == ('' if r[col] is None else str(r[col])), (r['key'], col)
                    count += 1
        if r['single_fixed_s'] is not None:
            assert r['station_s'] == r['single_fixed_s']
    assert checked == 96 and count == 21952 and len(tables['decisions']) == 2456
    return dict(archived_metric_rows=checked, archived_event_fields=count)


def run():
    d = Data()
    s = Stations(d)
    tables = defaultdict(list)
    for period, bounds in FOLDS.items():
        d.split(period, bounds)
        for earlier, later in ((d.extended, d.valid), (d.valid, d.test)):
            assert max(s.anchor[k] for k in d.key[earlier]) + 2100 < min(s.anchor[k] for k in d.key[later])
        models = plans(d, s)
        for g in (0, 1):
            group = d.tidal == g
            neg = int((d.valid & group & ~d.positive).sum())
            tables['splits'].append(dict(period=period, tidal=g, train=int((d.extended & group).sum()),
                calibration=int((d.valid & group).sum()), negative=neg, budget7=int(.07 * neg),
                budget10=int(.10 * neg), test=int((d.test & group).sum()),
                positive=int((d.test & group & d.positive).sum())))
        for mode in ['historical', 'matched10'] + (['matched121'] if period == 'main' else []):
            actions = {}
            for name, (z, t, a, cut) in models.items():
                if mode != 'historical':
                    if name == 'single_fixed':
                        continue  # matching would give precisely the recalibrated single
                    a, cut = evaluate_at(d, z, t, mode)
                actions[name] = a
                tables['thresholds'].append(dict(period=period, mode=mode, policy=name,
                                                 non_tidal=cut[0], tidal=cut[1]))
                if mode != 'historical':
                    for g in (0, 1):
                        neg = d.test & (d.tidal == g) & ~d.positive
                        expected = (49, 72)[g] if mode == 'matched121' else neg.sum() // 10
                        assert np.isfinite(a[neg]).sum() == expected
            ref = actions['station']
            for name, a in actions.items():
                met = d.metrics(a, d.test)
                assert met['timely'] + met['late'] + met['miss'] == met['pos']
                fields = dict(period=period, mode=mode, policy=name)
                tables['metrics'].append(dict(**fields, **met))
                tables['paired'].append(dict(**fields, **paired(d, d.test, a, ref)))
                if mode == 'historical' and period == 'main':
                    for group, mask in [('eligible5', d.ok[5]), ('tidal', d.tidal), ('non_tidal', ~d.tidal)]:
                        tables['groups'].append(dict(**fields, group=group, **d.metrics(a, d.test & mask)))
                    if name != 'station':
                        bootstrap(d, d.test, name, a, ref, tables)
            if mode == 'historical':
                detail(d, actions, tables)
        print(period, int(d.test.sum()), 'events replayed', flush=True)
    info = dict(sources=d.hashes, folds=FOLDS, python=sys.version.split()[0],
                numpy=np.__version__, scipy=scipy.__version__, sklearn=sklearn.__version__,
                seed=42, bootstrap_seed=20261228, drop=DROP, reference='station',
                **audit(tables))
    for name, rows in tables.items():
        save(name, rows, DEST)
    (DEST/'audit.json').write_text(json.dumps(info, indent=2)+'\n', encoding='utf8')
    print('Verified', info['archived_metric_rows'], 'archived rows and',
          info['archived_event_fields'], 'event fields.')


if __name__ == '__main__':
    run()
