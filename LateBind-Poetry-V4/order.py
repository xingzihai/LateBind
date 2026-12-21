"""Preference for original order, compared with interchanging stages 2 and 3 in poems of equal-length lines."""
from metrics import *
import sys
@torch.inference_mode()
def trial(model,v):
    db=corpus()['test']
    res=[['体裁','原作','交换承转后的作品','原序损失','交换损失']]
    for name in names[:4]:
        works=db[name];unit=len(works[0])//4
        alt=[s[:unit]+s[2*unit:3*unit]+s[unit:2*unit]+s[3*unit:] for s in works]
        ids1=torch.tensor([ids(s) for s in works]);ids2=torch.tensor([ids(s) for s in alt])
        cols=[t for t,k in enumerate(layout(name)) if k[2]>1 and t>=unit]
        result=[]
        for a,b in zip(ids1.split(16),ids2.split(16)):
            x=torch.cat((a,b))
            logit=model(prefix(x),neutral(name,len(x)))[0]
            z=F.cross_entropy(logit.flatten(0,1),x.flatten(),reduction='none').view(x.shape)[:,cols].mean(1)
            result.extend(zip(z[:len(a)].tolist(),z[len(a):].tolist()))
        print(v,name,sum(a<b for a,b in result),len(works),flush=True)
        res.extend([name,s,t,a,b] for s,t,(a,b) in zip(works,alt,result))
    print(v,'total',sum(row[3]<row[4] for row in res[1:]),len(res)-1)
    write_csv(v+'-order.csv',res)
if __name__=='__main__':
    torch.set_num_threads(2)
    if 'V4' not in sys.argv:trial(load3(),'V3')
    if 'V3' not in sys.argv:trial(load4(),'V4')
