"""What changes when only the opening is replaced? Also switch the learned planner off at inference for a diagnostic."""
from metrics import *
import argparse
def read(v,k):
    with open(v+'-'+k+'.csv',encoding='utf-8-sig') as f:return list(csv.reader(f))[1:]
@torch.inference_mode()
def opening(m,v):
    # Reuse original-ending scores from evaluate.py, choose same-form donors by a cyclic offset.
    raw=read(v,'ending')
    res=[['体裁','原作','仅替换首句','原收尾损失和','替换首句后收尾损失和','非句末字数']]
    for name in names[:12]:
        rows=[r for r in raw if r[0]==name];length=FORMS[name][0][0]
        x=torch.tensor([ids(r[1]) for r in rows])
        x[:,:length]=x[:,:length].roll(1,0)
        cols=[i for i,k in enumerate(layout(name)) if k[5]==3 and k[2]>1]
        result=[]
        for b in x.split(24):
            pred=m(prefix(b),neutral(name,len(b)))[0]
            loss=F.cross_entropy(pred.flatten(0,1),b.flatten(),reduction='none').view(b.shape)
            result.extend(loss[:,cols].sum(1).tolist())
        for i,(r,z) in enumerate(zip(rows,result)):
            res.append([name,r[1],rows[i-1][1][:length]+r[1][length:],float(r[7]),z,len(cols)])
    write_csv(v+'-first.csv',res)
    print(v,'first only',sum(a[3]<a[4] for a in res[1:]),len(res)-1,flush=True)
@torch.inference_mode()
def ablate(m):
    m.use_plan=False
    chapters=json.loads(Path('chapters.json').read_text())
    sample=[[k,p] for k,starts in chapters.items() for p in starts for _ in range(16)]
    rows=[['主题（不输入）','首句','样本号','直接输出','后两句新增主题字','句式']]
    for j in range(0,len(sample),96):
        part=sample[j:j+96]
        seq=batch(m,names[0],[p for k,p in part],seed=7100+j)
        for i,((k,p),w) in enumerate(zip(part,seq)):
            s=w.text
            ok=classify(s,names[0],set(),set())[0]
            words=''.join(sorted((set(s[12:])&set(THEMES[k]))-set(p))) if ok else ''
            rows.append([k,p,1+i%16,s,words,ok])
    write_csv('no-plan-echo.csv',rows)
    print('no plan echo',sum(bool(row[4]) for row in rows[1:]),flush=True)
    raw=read('V4','ending')
    rows=[['体裁','原作','仅替换首句','原收尾损失和','替换首句后收尾损失和','非句末字数']]
    for name in names[:4]:
        orig=[r for r in raw if r[0]==name]
        test=orig[:96]
        width=FORMS[name][0][0]
        cols=[i for i,k in enumerate(layout(name)) if k[5]==3 and k[2]>1]
        mix=[orig[i-1][1][:width]+r[1][width:] for i,r in enumerate(test)]
        data=torch.tensor([ids(t) for t in [r[1] for r in test]+mix])
        result=[]
        for b in data.split(20):
            pred=m(prefix(b),neutral(name,len(b)))[0]
            cost=F.cross_entropy(pred.flatten(0,1),b.flatten(),reduction='none').view_as(b)
            result.extend(cost[:,cols].sum(1).tolist())
        rows.extend([name,t[1],k,a,b,len(cols)] for t,k,a,b in zip(test,mix,result,result[len(test):]))
    write_csv('no-plan-first.csv',rows)
    print('no plan subset opening',sum(a[3]<a[4] for a in rows[1:]),len(rows)-1)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('version',choices=['V3','V4','ablate','all'])
    a=p.parse_args()
    torch.set_num_threads(a.threads)
    if a.version in ('V3','all'):opening(load3(),'V3')
    if a.version in ('V4','all'):opening(load4(),'V4')
    if a.version in ('ablate','all'):ablate(load4())
