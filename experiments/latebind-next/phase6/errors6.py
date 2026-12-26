"""Pre-specified secondary accounting. Reuse the question log, never rescore a model."""
import csv,gzip
from collections import Counter,defaultdict
from profile6 import read,save,D
LABELS=['ok','person','own_yesterday','other_yesterday','endpoint','punctuation','special','other']
def tagged(body,q,pred,error):
    if error!='yesterday':return error
    assert q[2:]=='今天在哪？'
    yesterday=body.split('昨天'+q[:2]+'在',1)[1][:2]
    return 'own_yesterday' if pred==yesterday else 'other_yesterday'
def report(path):
    tab=defaultdict(Counter)
    with gzip.open(path,'rt',encoding='utf-8') as f:
        for r in csv.DictReader(f):
            u,a=r['model'].split('-')
            tag=tagged(r['body'],r['question'],r['predicted'],r['error'])
            assert tag in LABELS
            d=float(r['margin'])
            result='positive' if d>0 else 'tie' if d==0 else 'negative'
            for arm in ([a,'Q0'] if a=='R0' and u.startswith('G1C1') else [a]):
                tab[r['panel'],arm,result][tag]+=1
    table=[]
    for r in read('stable.csv'):
        p,a=r['panel'],r['arm']
        sums=Counter()
        for result in ['positive','tie','negative']:
            c=tab[p,a,result]
            sums.update(c)
            table.append(dict(panel=p,arm=a,margin=result,n=sum(c.values()),errors=sum(c.values())-c['ok'],**{k:c[k] for k in LABELS}))
        assert sum(sums.values())==int(r['questions'])
        for tag in LABELS:assert sums[tag]==int(r['em' if tag=='ok' else tag]),(a,p,tag)
    save('rank-errors.csv',table)
def decide():
    by={(r['contrast'],r['panel']):float(r['avg']) for r in read('summary.csv')}
    f=read('factors.csv')
    out=[]
    for left,right in [('R100','R0'),('R0','R100')]+[(a,b) for a in ('R25','R50','R75') for b in ('R0','R100')]+[('Q1','R0'),('Q1','Q2')]:
        q=left=='Q1'
        mixed=left in ('R25','R50','R75')
        direction=-1 if left=='R0' else 1
        name=left+'-'+right if direction==1 else right+'-'+left
        vals={p:by[name,p]*direction for p in ('rect4','last','first','diff','reverse')}
        strata={r['factor']+r['value']:direction*float(r['delta']) for r in f if r['panel']=='rect4' and r['contrast']==name and r['factor'] in ['pool','order']}
        assert len(strata)==4
        cutoff=3 if mixed else 5
        passed=vals['rect4']>=cutoff and min(strata['pool1'],strata['pool2'])>0
        if not q:
            passed=passed and min(strata['order1'],strata['order2'])>0 and min(vals['diff'],vals['last'])>=-3
        out.append(dict(arm=left,ref=right,threshold=cutoff,**vals,**strata,passes_comparison=int(passed)))
    for r in out:r['passes_jointly']=int(all(x['passes_comparison'] for x in out if x['arm']==r['arm']))
    save('decision.csv',out)
if __name__=='__main__':
    from freeze6 import frozen,OUT
    assert len(frozen())==176
    report(OUT/'private'/'questions.csv.gz')
    decide()
