"""A standalone question-first pointer with 32 learned scalars. No model scores."""
from filter import build,story,calc,softmax,pool,NAMES,random,np
from shortcuts import REPORT,write
from collections import deque
import re

def vectorize(t,q,mode):
    chunks={q[k:k+2] for k in range(len(q)-1)}
    f=np.zeros((len(t),16),'f')
    matches=deque()
    for i,x in enumerate(t):
        if x in '。，':
            matches.clear()
            continue
        while matches and i-matches[0][0]>=8: matches.popleft()
        if i and t[i-1:i+1] in chunks: matches.append((i,t[i-1:i+1]))
        if not matches: continue
        if mode=='joint':
            two=len({k for j,k in matches})>1
            for j,k in matches: f[i,8*int(two)+i-j]=1
        else:
            active=matches if mode=='add' else [matches[-1]]
            for j,k in active:
                f[i,i-j]=1
                f[i,8+i-j]=float(k==q[:2])
    return f

def fit(rows,mode):
    width=max(len(r[3]) for r in rows)
    X=np.zeros((len(rows),width,16),'f')
    mask=np.full((len(rows),1,width),-np.inf,'f')
    y=[]
    for i,(_,_,_,t,q,a) in enumerate(rows):
        assert len(a)==2 and t.count(a)==1
        X[i,:len(t)]=vectorize(t,q,mode)
        mask[i,0,:len(t)]=np.where([z in '。，' for z in t],-np.inf,0)
        y.append([t.index(a),t.index(a)+1])
    y=np.array(y)
    theta=np.zeros((2,16),'f')
    m,v=theta.copy(),theta.copy()
    rng=np.random.default_rng(288)
    step=0
    for _ in range(6):
        for idx in np.split(rng.permutation(len(X)),len(X)//64):
            x=X[idx]
            prob=softmax(mask[idx]+theta@x.swapaxes(1,2))
            prob[np.arange(len(x))[:,None],np.arange(2)[None,:],y[idx]]-=1
            g=(prob@x).mean(0)+.0005*theta
            step+=1
            m=.9*m+.1*g
            v=.98*v+.02*g*g
            theta-=.08*m/(1-.9**step)/(np.sqrt(v/(1-.98**step))+1e-8)
    return theta

def predict(theta,mode,t,q):
    s,e=theta@vectorize(t,q,mode).T
    best=-np.inf
    out=''
    for piece in re.finditer('[^。，]+',t):
        left=piece.start()
        for j in range(left,piece.end()):
            if s[j]>s[left]: left=j
            if s[left]+e[j]>best:
                best=s[left]+e[j]
                out=t[left:j+1]
    return out

def extra(kind):
    names=pool(NAMES[2])
    for n in range(128):
        rng=random.Random(500130+n)
        people=rng.sample(names,24)
        dest=people[8:]
        seq=rng.sample(range(16),16)
        for side in [0,1]:
            loc=list(dest)
            if side:
                for a,b in [(0,1),(8,9)]: loc[a],loc[b]=loc[b],loc[a]
            clauses=[]
            for j in seq:
                person,time=people[j%8],('今天','昨天')[j//8]
                if kind=='separate': clauses.append(f'说起{person}，{time}在{loc[j]}。')
                elif kind=='longer': clauses.append(f'{time}{person}去了{loc[j]}。')
                else: clauses.append(f'{time}{person}在{loc[j]}。')
            for k in (0,9):
                time=('今天','昨天')[k//8]
                yield [2,n,side,''.join(clauses),people[k%8]+time+'在哪？',loc[k]]

def run():
    output={}
    rows=list(build('train'))
    for mode in ['add','last','joint']:
        theta=fit(rows,mode)
        result={}
        for split in ['prior','reverse','three','rewrite','alias','eight','longer','separate']:
            test=list(story() if split=='prior' else extra(split) if split in ('eight','longer','separate') else build(split))
            pred=[predict(theta,mode,r[3],r[4]) for r in test]
            result[split]=calc(test,pred)['all'] if test[0][0]!=2 else extra_summary(test,pred)
        output[mode]=dict(theta=theta.tolist(),result=result)
        print(mode,[(k,round(v['all_four'],3)) for k,v in result.items()],flush=True)
    write(REPORT/'clauses.json',output)

def extra_summary(test,pred):
    ok=np.array([r[-1]==z for r,z in zip(test,pred,strict=True)]).reshape(-1,4)
    return dict(questions=len(pred),em=ok.mean(),all_four=ok.all(1).mean(),same_story_both=ok.reshape(-1,2).all(1).mean())

if __name__=='__main__': run()
