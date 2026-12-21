"""CPU poetry generation. All words are sampled from the trained model. Optional controls are described in README."""
from craft import *
import math
import functools
BOOK=json.loads(Path('rhymes.json').read_text())
PAIRS=json.loads(Path('pairs.json').read_text())
PLANS={'江南':'雨舟烟归','思乡':'月雁客归','送别':'柳酒舟远','春景':'春花燕归','秋夜':'月霜灯梦','山居':'山泉竹闲','边塞':'沙关马风','怀古':'城台古今','相思':'花月书梦','咏梅':'雪枝香春'}
PUNCT=[I['，'],I['。']]
def genre(name):return '词' if name in names[4:10] else '曲' if name in names[10:12] else '诗'

def rule(name,i):
    if name=='西江月' and i in [3,7]:return 0,1
    if name=='菩萨蛮':return i//2,1-i//2%2
    if i not in FORMS[name][2]:return -1,-1
    if genre(name)=='曲':return 0,2
    if name in ['蝶恋花','如梦令']:return 0,1
    return 0,0
@functools.lru_cache(None)
def groups(name,tone):
    gs=BOOK[genre(name)]
    out=collections.defaultdict(list)
    for k,(p,z) in enumerate(gs,1):
        if name=='西江月' and not(p and z):continue
        for c in (p if tone==0 else z if tone==1 else p+z):
            if k not in out[c]:out[c].append(k)
    return out
def time_ids(name,c):
    return tensorize(name,torch.tensor(c,dtype=torch.long))
class Stream:
    def __init__(self,m,n,c=None,prompts=None):
        self.m=m;self.c=c;self.v3=isinstance(m,Verse)
        if self.v3:
            self.form=int(c[0,0,0])-7900
            self.tok=[];self.raw=[]
        self.v4=isinstance(m,Craft)
        if self.v4:
            self.phase,_,self.opening,_=positions(names[self.form])
            supplied=None
            if prompts and all(len(p)==self.opening for p in prompts):
                supplied=torch.tensor([ids(p) for p in prompts])
            self.context=m.plans(c,supplied)
            self.initial=self.describe()
            self.supplied=supplied is not None
        self.n=n
        self.state=[torch.zeros(n,256) for _ in range(8)]
        self.z=torch.zeros(n,32) if self.v3 else torch.zeros(n,4,32)
        self.k=[];self.v=[];self.acc=0
        self.pos=0
    def describe(self):
        _,_,d,z=self.context
        scores=d+.22*z[-1]
        if len(z)>2:scores[:,0]=z[-1][:,0]-z[0][:,0]+.22*z[-1][:,0]
        # Describe the more specific fields. Do not restate any of the 10 topic labels.
        distinct=scores-.38*scores.mean(1,keepdim=True)
        return ['·'.join(LABELS[j+10] for j in row) for row in distinct[:,:,10:].argmax(-1).tolist()]
    @torch.no_grad()
    def tick(self,token):
        t=self.pos;self.pos+=1
        m=self.m;x=m.emb(token)*8
        if self.v3:
            self.tok.append(token);self.raw.append(x)
            x=x+m.recall(torch.stack(self.raw,1),self.form,t)[:,0]
        if self.v4:
            if t==self.opening and not self.supplied:
                self.context=m.plans(self.c,torch.stack(self.tok[1:],1))
            x=x+self.context[0][:,self.phase[t]]
        if self.c is not None:
            cue=self.c[:,t]
            x=x+(m.emb(cue)*(m.gain*(cue!=0)).unsqueeze(-1)).sum(1)
        for i,l in enumerate(m.blocks):
            f,v=l.fv(l.norm1(x)).chunk(2,-1)
            f=(f+l.b).sigmoid().clamp_min(.15)
            self.state[i]=f*self.state[i]+(1-f)*v.tanh()
            x=x+l.wo(self.state[i])
            a,b=l.w12(l.norm2(x)).chunk(2,-1)
            x=x+l.w3(F.silu(a)*b)
            if i==3:
                q,k,v=m.qkv(m.norm(x)).split([256,64,64],-1)
                self.k.append(k);self.v.append(v)
                self.k=self.k[-64:];self.v=self.v[-64:]
                q=q.view(self.n,4,64)
                age=m.mask[:,len(self.k)-1,:len(self.k)]
                w=(q@torch.stack(self.k,2)/8+age).softmax(-1)
                x=x+m.proj((w@torch.stack(self.v,1)).flatten(1))
        h=m.final(x)
        if 0<t<=5:self.acc=self.acc+h/5
        if t==5:self.mem=m.val(self.acc) if self.v3 else F.pad(m.val(self.acc)[:,None],(0,0,0,3))
        if t>=5:
            f,u,v=m.factors(h[:,None])
            self.z=f[:,0]*self.z+u[:,0]*(v[:,0]*self.mem).sum(-1,keepdim=True)
            h=h+m.out(self.z.flatten(1))
        y=F.linear(h,m.emb.weight)
        if self.v3:
            y=m.condition(y[:,None],torch.stack(self.tok,1),self.form,t)
            if self.v4:y=m.adjust(y,self.context[1],self.form,t)
            y[:,:,len(VOC):]=-1.e4
            return y[:,0]
        return y

@functools.lru_cache(None)
def allowed(name,tone,group):
    match=groups(name,tone)
    keep=[I[c] for c,gs in match.items() if not group or group in gs]
    return np.array(keep,dtype=np.int32)
def tone_hint(name,line,col):
    if genre(name)!='诗':return ''
    lens=FORMS[name][0]
    n=lens[line]
    pattern=['仄仄平平仄','平平仄仄平','平平平仄仄','仄仄仄平平'][line%4]
    if n==7:pattern=('平平' if pattern[0]=='仄' else '仄仄')+pattern
    return pattern[col] if col%2 or col==n-1 else ''
@functools.lru_cache(None)
def tone_ids(tone):
    return [I[c] for c in BOOK[tone]]
class Writer:
    def __init__(self,name,prompt,theme,mood,rhyme,plan,temp,k,guided):
        self.name=name;self.prompt=prompt;self.topic=theme;self.mood=mood;self.rhyme=rhyme
        self.plan=plan;self.temp=temp;self.k=k;self.guided=guided
        self.layout=layout(name);self.text='';self.r={};self.used=collections.defaultdict(set);self.scores=[]
        self.phases=set()
        self.tone=genre(name)
    def draw(self,raw,rand):
        t=len(self.text);name=self.name;s=self.text
        i,j,rem,punct,r,stage=self.layout[t]
        gid,tone=rule(name,i)
        isend=rem==1 and gid>=0
        l=raw[:len(VOC)].copy()
        l[:2]=-np.inf
        forced=None
        if t<len(self.prompt):forced=self.prompt[t]
        elif self.guided:
            if not rem:forced=punct
            elif name=='如梦令' and i==5:forced=s[t-3]
        if forced is None:
            if self.guided:
                l[PUNCT]=-np.inf
                if isend:
                    keep=allowed(name,tone,self.r.get(gid,self.rhyme if gid==0 else 0))
                    a=l[keep].copy()
                    l[:]=-np.inf;l[keep]=a
                    if genre(name)!='曲':
                        for v in self.used[gid]:l[I[v]]=-np.inf
                for c,n in collections.Counter(s).items():
                    l[I[c]]-=min(3.,n*1.18)
                if s:
                    for a,b in zip(s,s[1:]):
                        if s[-1]==a and a not in '，。':l[I[b]]-=9
                    if j:
                        if len(s)>1 and s[-2]==s[-1]:l[I[s[-1]]]=-np.inf
                        for c,p in PAIRS.get(s[-1],{}).items():
                            l[I[c]]+=p*(.91 if j%2 else .29)
                for c in THEMES.get(self.topic,''):
                    if c not in s:l[I[c]]+=.57
                for c in MOODS.get(self.mood,''):
                    if c not in s:l[I[c]]+=.24
                if self.plan and self.plan[stage] not in s:
                    l[I[self.plan[stage]]]+=.72
                hint=tone_hint(name,i,j)
                if hint:l[tone_ids(hint)]+=.74
            k=min(self.k,len(VOC)-2)
            top=np.argpartition(-l,k)[:k]
            top=top[np.argsort(-l[top])]
            if not np.isfinite(l[top[0]]):raise ValueError('当前韵部没有可用候选字，请换韵部')
            probs=np.exp((l[top]-l[top[0]])/self.temp).astype(float)
            idx=top[min(np.searchsorted(np.cumsum(probs),rand*probs.sum()),k-1)]
            c=VOC[idx]
            d=raw-raw.max()
            self.scores.append(float(d[idx]-np.log(np.exp(d).sum())))
        else:c=forced
        if self.guided and isend:
            if gid not in self.r:
                gs=groups(name,tone).get(c,[])
                if self.rhyme and gid==0:self.r[gid]=self.rhyme
                elif gs:self.r[gid]=max(gs,key=lambda g:len(allowed(name,tone,g)))
            self.used[gid].add(c)
        self.text+=c
        return I[c]
    def score(self):
        s=self.text
        lines=re.findall('[一-鿿]+',s)
        letters=''.join(lines)
        score=float(np.mean(self.scores)) if self.scores else -20.
        score+=.17*len(set(letters)&set(THEMES.get(self.topic,'')))
        score+=.07*len(set(letters)&set(MOODS.get(self.mood,'')))
        score-=.28*sum(max(n-2,0) for c,n in collections.Counter(letters).items())
        score+=.16*len(set(self.plan)&set(letters))
        score+=.028*sum(PAIRS.get(a,{}).get(b,0) for ln in lines for a,b in zip(ln,ln[1:]))
        score-=.45*sum(len(ln)>2 and ln[-1]==ln[-2] for ln in lines)
        return round(score,5)
@torch.inference_mode()
def batch(model,name,prompts,theme=None,mood=None,rhyme=0,plan='',temp=.8,topk=32,guided=False,seed=7,v1=False):
    if plan and (len(plan)!=4 or not all(c in I for c in plan)):raise ValueError('规划需要四个词表内的字')
    if v1 and name!='五言四句':raise ValueError('V1 is limited to 24 positions.')
    if any(any(c not in I for c in p) or len(p)>FORMS[name][0][0] for p in prompts):raise ValueError('请用词表内汉字，长度不要超出首句')
    if not (0<temp<=2 and 1<=topk<=256):raise ValueError('Invalid sampling settings')
    if not 0<=rhyme<=len(BOOK[genre(name)]):raise ValueError('Invalid rhyme number')
    if rhyme and not len(allowed(name,rule(name,FORMS[name][2][0] if name!='菩萨蛮' else 0)[1],rhyme)):
        raise ValueError('该韵部不适用于所选词牌')
    n=len(prompts)
    writers=[Writer(name,p,theme,mood,rhyme,plan,temp,topk,guided) for p in prompts]
    cues=None if v1 else time_ids(name,[controls(name,theme,mood,rhyme if genre(name)=='诗' else 0,plan)]*n)
    state=Stream(model,n,cues,prompts)
    token=torch.zeros(n,dtype=torch.long)
    randoms=np.random.default_rng(seed).random((n,len(layout(name))))
    for t in range(len(layout(name))):
        logits=state.tick(token).numpy()
        if v1:logits[:,7326:]=-np.inf
        token=torch.tensor([w.draw(y,float(u)) for w,y,u in zip(writers,logits,randoms[:,t])])
    if state.v4:
        for w,first,updated in zip(writers,state.initial,state.describe()):
            w.before=first;w.after=updated
    return writers
if __name__=='__main__':
    import argparse
    torch.set_num_threads(2)
    p=argparse.ArgumentParser()
    p.add_argument('--form',choices=names,default='五言四句')
    p.add_argument('--prompt',default='')
    p.add_argument('--theme',choices=topics)
    p.add_argument('--mood',choices=moods)
    p.add_argument('--rhyme',type=int,default=0)
    p.add_argument('--plan',default='')
    p.add_argument('--seed',type=int,default=7)
    p.add_argument('--count',type=int,default=8)
    p.add_argument('--temperature',type=float,default=.8)
    p.add_argument('--free',action='store_true')
    p.add_argument('--v3',action='store_true')
    a=p.parse_args()
    plan=a.plan or (PLANS.get(a.theme,'') if not a.free else '')
    out=batch(load3() if a.v3 else load4(),a.form,[a.prompt]*a.count,a.theme,a.mood,a.rhyme,plan,a.temperature,guided=not a.free,seed=a.seed)
    for s in sorted(out,key=lambda w:-w.score()):
        if hasattr(s,'before'):print('动笔前',s.before,'首句后',s.after)
        print(s.score(),s.text)
