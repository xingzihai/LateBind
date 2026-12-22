"""Data-only supplemental audit. No trained model input or access to confirmation scores."""
from data5 import *
def details():
    c=codec()
    record={}
    used=set()
    for k in ('P0','P1','P2','P3','dev','confirm'):
        data=get(k)
        train=k.startswith('P')
        ps=['H'] if train else PAN
        local=set()
        for p in ps:
            u={}
            txt=set();qa=set();names0=set();answer=Counter();starts=Counter();gaps=Counter();tokens=Counter();facts=set()
            for t,q,y,i,m,s,j,ns,loc in (train_rows(data,'H') if train else view(data,p)):
                txt.add(norm(t));qa.add((norm(t),norm(q)))
                answer[y]+=1;starts[t.index(y)]+=1;names0.add(ns[j]);tokens.update(t+q)
                gaps[(data[i]['gap'],m,s,norm(q).startswith('今天'),t.index(y))]+=1
                facts.add((ns[j],y))
            assert not txt&used
            local.update(txt)
            assert all(len(c.encode(x))==1 for x in tokens)
            u.update(texts=len(txt),questions=len(qa),answers=len(answer),names=len(names0),facts=len(facts),positions=starts,
                     counts_hash=key(json.dumps(tokens,sort_keys=True)),answers_hash=key(json.dumps(answer,sort_keys=True)),
                     layout_hash=key(str(sorted(gaps.items()))),untrained=sorted(set(tokens)-set(readj(REP/'data.json')['mapping'])))
            if train:
                check=(tokens,answer,starts,gaps)
                if k=='P0':base=check
                else:assert check==base
            record[k+'-'+p]=u
        used.update(local)
    historic=list(csv.DictReader((ROOT/'phase4/reports/confirm-main.csv').open()))
    old=[int(r['all']) for r in historic if r['panel']=='rect4' and r['model'].startswith('read-mean-H-')]
    assert old==[117,510,0,55,0,0]
    record['old']=dict(rect4=old,total=sum(old),overlap={k:len(set(POOLS[k])&set(readj(ROOT/'phase4/reports/data.json')['pools'][k])) for k in POOLS})
    record['city_coverage']=len(CITIES)
    write(REP/'coverage.json',record)
    print(record['old'])
if __name__=='__main__':details()
