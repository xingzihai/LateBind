"""Read all public Phase V numeric rows. Reverse is absent from confirm-units."""
from common import ROOT,write
import csv,json
from collections import Counter
d=ROOT/'phase5/reports'
files={p.stem:list(csv.DictReader(p.open())) for p in d.glob('*.csv')}
rows=files['confirm-units']
main=files['confirm-main']
assert len(rows)==288 and len(main)==162
def delta(p,o='',pair=None):
    return sum((1 if '-B-' in r['model'] else -1)*int(r['group']) for r in rows if '-A-' not in r['model'] and r['panel']==p and r['model'].endswith(o) and (not pair or r['identity'] in pair))
a=[delta('last'),delta('last',pair=['张明+陈明','张晴+陈晴']),delta('rect4'),delta('rect4','331'),delta('rect4','907')]
assert a==[160,147,448,445,3]
for r in main:
    sub=[u for u in rows if u['model']==r['model'] and u['panel']==r['panel']]
    if sub:
        for k,v in zip(['group','doc','rank','correct'],['all','both','rank','em']):
            assert sum(int(x[k]) for x in sub)==int(r[v])
def B(p):
    return [sum(int(r[k]) for r in main if r['panel']==p and '-B-' in r['model']) for k in ['rank','lost','both','docs']]
assert B('last')==[5959,0,5959,6144] and B('reverse')==[4019,1645,2374,6144]
assert len(files['training'])==18
result=dict(net_B_C=a,B_last=B('last'),B_reverse=B('reverse'),columns='rank lost both docs',parsed={p:len(f) for p,f in files.items()})
print(result)
write(ROOT/'phase6/reports/prior.json',result)
