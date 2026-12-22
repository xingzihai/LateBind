"""Trainable causal correction on frozen logits. No labels are used to build the features."""
from binding import story,calc
from shortcuts import OUT,write
import random
from address import params,prepare,inputs,extract
from decode import load
from net import encode,np
from design import pool
from scenes import NAMES
from mixture import softmax
from pilot import save
import sys,json
from common import digest

def build(split):
    # p=0 and 1 select familiar names or novel names.
    for p in ([0] if split=='train' else [0,1]):
        names=pool(NAMES[p])
        for n in range(1024 if split=='train' else 64):
            rng=random.Random(561012+n+3000*p+(0 if split=='train' else 77000))
            u,v,a,b,c,d,x,y,z=rng.sample(names,9)
            for side in (0,1):
                here,there=(a,b) if side==0 else (b,a)
                def sentence(who,first,last):
                    if split=='reverse': return f'今天{who}在{last}，昨天{who}在{first}。'
                    if split=='rewrite': return f'{who}昨天待在{first}，{who}今天去了{last}。'
                    return f'昨天{who}在{first}，今天{who}在{last}。'
                sentences=[sentence(u,c,here),sentence(v,d,there)]
                if n%2: sentences.reverse()
                if split=='three': sentences.insert(n%3,sentence(x,y,z))
                if split=='alias': sentences.insert(0,f'小甲是{u}的代号，小乙是{v}的代号。')
                text=''.join(sentences)
                for k,(person,target) in enumerate(((u,here),(v,there))):
                    subject=('小甲','小乙')[k] if split=='alias' else person
                    q=subject+('今天去了哪里？' if split=='rewrite' else '今天在哪？')
                    yield [p,n,side,text,q,target]

def features(text,q,mask,N):
    if mask: q=q[2:]
    chars={q[k:k+2] for k in range(len(q)-1)}
    f=np.zeros((N,16),dtype='f')
    for j in range(1,len(text)):
        if text[j-1:j+1] in chars:
            a=j+2
            n=min(16,N-a)
            f[a+np.arange(n),np.arange(n)]=1.
    return f

def logits(rows,mode,w,c):
    width=max(len(r[3]) for r in rows)+2
    base=np.full((len(rows),2,width),-np.inf,dtype='f')
    for j in range(0,len(rows),32):
        b=rows[j:j+32]
        x,lens,final=inputs(c,[(t,q) for _,_,_,t,q,y in b])
        h=encode(w,mode,x,np.zeros_like(x))[0]
        D=h.shape[-1]
        query=(h[np.arange(len(h)),final]@w['span']).reshape(len(h),2,D)
        ix=np.arange(max(lens))
        dl=(query@h[:,ix+(ix>=2)].swapaxes(1,2))*D**-.5
        base[j:j+len(b),:,:len(ix)]=np.where(ix[None,None,:]<lens[:,None,None],dl,-np.inf)
    return base

def fit(rows,raw,mask):
    F=np.stack([features(t,q,mask,raw.shape[-1]) for _,_,_,t,q,y in rows])
    starts=np.array([t.index(y)+2 for _,_,_,t,q,y in rows])
    target=np.stack((starts,starts+1),1)
    theta=np.zeros((2,16),'f')
    rng=np.random.default_rng(288)
    m=theta.copy()
    v=theta.copy()
    step=0
    for _ in range(6):
        indices=rng.permutation(len(rows))
        for j in range(0,len(indices),64):
            idx=indices[j:j+64]
            x=F[idx]
            prob=softmax(raw[idx]+theta@x.swapaxes(1,2))
            prob[np.arange(len(x))[:,None],np.arange(2)[None,:],target[idx]]-=1
            g=(prob@x).mean(0)+.0005*theta
            step+=1
            m=.9*m+.1*g
            v=.98*v+.02*g*g
            theta-=.08*m/(1-.9**step)/(np.sqrt(v/(1-.98**step))+1e-8)
    return theta

def predict(rows,raw,theta,mask):
    ans=[]
    for r,score in zip(rows,raw):
        t,q=r[3:5]
        s,e=score+theta@features(t,q,mask,score.shape[1]).T
        i,j=np.triu_indices(len(t))
        ok=(j-i)<10
        i,j=np.r_[0,1,i[ok]+2],np.r_[0,1,j[ok]+2]
        k=np.argmax(s[i]+e[j])
        ans.append(extract(t,i[k],j[k]))
    return ans

def run(m,s):
    name=f'{m}-{s}'
    c=prepare('char')
    path=params(m,s)
    w=load(path)
    rows=list(build('train'))
    seen={r[3] for r in rows}
    assert len(seen)==2048
    x=logits(rows,m,w,c)
    weights={'base':np.zeros((2,16),'f'),'masked':fit(rows,x,True),'matched':fit(rows,x,False)}
    out={}
    for split in ['prior','reverse','three','rewrite','alias']:
        test=list(story()) if split=='prior' else list(build(split))
        assert not seen.intersection(r[3] for r in test)
        scores=logits(test,m,w,c)
        out[split]={k:calc(test,predict(test,scores,v,k=='masked')) for k,v in weights.items()}
    old=json.loads((OUT/(name+'.binding')).read_text())
    assert out['prior']['base']==old
    rec=dict(backbone=digest(path),extra_parameters=32,results=out,
             weights={k:v.tolist() for k,v in weights.items() if k!='base'})
    write(OUT/(name+'.filter'),rec)
    print(name,[(k,round(v['matched']['all']['all_four'],3)) for k,v in out.items()],flush=True)

if __name__=='__main__':
    run(sys.argv[1],int(sys.argv[2]))
