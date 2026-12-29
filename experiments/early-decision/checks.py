"""Check the archived cohort, exported policies, budgets and event accounting."""
import csv
import json
from pathlib import Path
from station import curve, memory
from detector import decide

HERE = Path(__file__).resolve().parent
OUT = HERE/'results'


def read(name):
    with (OUT/(name+'.csv')).open(encoding='utf8',newline='') as f:
        return list(csv.DictReader(f))


def run():
    assert [len(read('round'+str(i))) for i in range(1,4)]==[240,360,944]
    assert len(read('neighbor_delays'))==72
    assert len(read('decisions'))==985+583
    assert len({r['key'] for r in read('decisions')})==985+583
    expected = {
        ('old58','historical'):(97,52,147,121),
        ('old25','historical'):(114,73,109,144),
        ('station','historical'):(118,73,105,110),
        ('simple17','historical'):(112,68,116,116),
        ('shared-0.70','historical'):(112,73,111,100),
    }
    budget = {}
    metrics = {}
    for r in read('metrics'):
        p,name,m = r['period'],r['policy'],r['mode']
        metrics[p,name,m] = r
        assert sum(int(r[k]) for k in ('timely','late','miss'))==int(r['pos'])
        assert int(r['lead15'])<=int(r['lead10'])<=int(r['timely'])
        assert int(r['before5'])<=int(r['by5'])<=int(r['timely'])
        if m!='historical':
            assert budget.setdefault((p,m),r['fp'])==r['fp']
        if p=='main' and (name,m) in expected:
            assert tuple(int(r[k]) for k in ('timely','late','miss','fp'))==expected[name,m]
    for mode,names,correct in [
            ('matched10',['old58','simple17','station','shared-0.70'],[79,88,96,104]),
            ('matched121',['old58','old25','single','no_history','no_repeat','station'],[97,102,103,102,115,121]),
            ('subset66',['once5','old58'],[68,83])]:
        assert [int(metrics['main',name,mode]['timely']) for name in names]==correct
    for r in read('groups'):
        if r['period']=='main' and r['group']=='eligible5' and r['mode']=='historical' and r['policy']=='station':
            assert [int(r[k]) for k in ('n','pos','timely','late','miss','fp')]==[859,192,118,22,52,108]
    # Contemporaneous or future history must have zero influence.
    past = [(0,2.),(3600,5.)]
    assert memory(past,100000,3)==memory(past+[(99000,8.),(110000,14.)],100000,3)
    assert curve([0,60,120],[.6,.8,7],1)==curve([0,60],[.6,.8],1)
    assert curve([0,60],[.6,4.],1) is None
    assert curve([0,300],[.6,1.2],1) is None
    model = json.loads((OUT/'candidate.json').read_text())
    for values in ([],[(0,.6)],[(0,.6),(60,4.)],[(0,.6),(481,2.)]):
        assert decide(values,False,model) is None
    print('Passed cohort, baseline, prior archive, matched budgets, prefix and timing checks.')


if __name__=='__main__':
    run()
