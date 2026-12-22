"""Use actual decoded strings in addition to historical address-change counts."""
from analyze4 import *
def report(split):
    data=get(split)
    rows=[]
    for n in json.loads((REP/'freeze.json').read_text())['models']:
        for p in panels(n):
            if p in GRID or size(p)!=2:continue
            a=fetch(n,split,p)
            answers=[]
            for t,q,y,i,m,s,j,*_ in view(data,p):
                x=a[i,m,s,j]
                text=extract(t,*map(int,x[:2]))
                assert (text==y)==bool(x[2])
                answers.append(text)
            z=np.array(answers).reshape(-1,2)
            change=z[:,0]!=z[:,1]
            e=events(a)
            rows.append(dict(model=n,panel=p,docs=len(change),literal_change=change.sum(),address_change=e['changed'].sum(),
                             changed_but_not_both=(change & ~e['both'].reshape(-1)).sum()))
    table(split+'-literal.csv',rows)
if __name__=='__main__':report(sys.argv[1])
