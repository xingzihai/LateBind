"""Regression checks on archived research tables. Never execute generated programs."""
from archive38 import *
from tempfile import TemporaryDirectory
V=P(__file__).resolve().parent
with TemporaryDirectory() as temp:
    out=P(temp)
    recalc(V/'evidence',out)
    for f in out.glob('*.csv'):
        assert f.read_bytes()==(V/f.name).read_bytes(),f.name
    assert len(list(csv.DictReader((out/'micro.csv').open())))==14
    assert len(list(csv.DictReader((out/'development.csv').open())))==8
    log=rows(next((V/'evidence/pilot1/CR').glob('steps*.jsonl')))
    second=rows(next((V/'evidence/pilot2/CR').glob('steps*.jsonl')))
    for a,b in zip(log,second):
        for k in ('ce','grad','lr','g','seen'):assert a[k]==b[k]
    assert len(log)==258 and len(second)==800
    assert read(V/'replay-cpu.json')['identical']
    assert len(read(V/'splits38.json'))==5
    print('CPU tables, replay, interrupted prefix and endpoint OK')
