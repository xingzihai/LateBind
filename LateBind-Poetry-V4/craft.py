from planner import *
import functools
# Fixed label-to-character support. The plan proposes concepts, never masks a character.
SUPPORT=LOOK / LOOK.sum(1,keepdim=True).clamp_min(1).pow(.62)
ACTIVE=torch.where(LOOK.sum(1)>0)[0]
@lru_cache(None)
def positions(name):
    line=FORMS[name][0][0];k,starts=slots(name)
    # Do not add a semantic bias on any line ending, punctuation, or partial first line.
    strength=torch.tensor([0 if p[2]<=1 else (.30 if i<line else [.37,.42,.42,.55][p[5]]) for i,p in enumerate(layout(name))])
    return k,starts,line,strength
class Craft(Verse):
    def __init__(self):
        super().__init__()
        self.mixed_rhyme=True;self.use_plan=True;self.calibrated=False
    @torch.no_grad()
    def initialize(self):
        self.load_state_dict(torch.load('v3.pt',weights_only=True,map_location='cpu'))
        w=torch.load('initial-plan.pt',weights_only=True);i=0
        for a,b in SLICES:
            self.emb.weight[a:b].copy_(w[i:i+b-a]);i+=b-a
    def plans(self,c,first=None):
        name=names[int(c[0,0,0])-7900]
        _,starts,width,_=positions(name)
        n=len(c)
        blank=torch.zeros(n,dtype=torch.long)
        zero=torch.zeros(n,width,dtype=torch.long)
        sem=semantic(self)
        fi=c[:,0,0]-7900
        tag=c[:,0,3];mood=c[:,0,4];hints=c[:,starts,6]
        null=features(fi,blank,blank,torch.zeros_like(hints),zero,sem)
        ask=features(fi,tag,mood,hints,zero,sem)
        chunks=[null,ask]
        if first is not None:chunks.append(features(fi,tag,mood,hints,first,sem))
        w=pack(self)
        state,score=forecast(w,torch.cat(chunks))
        state=state.split(n);score=score.split(n)
        # Freeze the first segment's plan when the opening is supplied by the stream.
        ctx=torch.cat((state[1][:,:1],state[-1][:,1:]),1)
        logits=torch.cat((score[1][:,:1],score[-1][:,1:]),1)
        delta=logits-score[0]
        echo=(score[-1][:,0]-score[0][:,0]).clamp(-2.5,2.5)
        delta=delta+echo[:,None]*delta.new_tensor([0,.08,.05,.23])[None,:,None]
        shift=ctx@unpack(w)[3]
        adv=delta.clamp(-2.2,2.2)@SUPPORT[ACTIVE].T
        if not self.use_plan:shift=shift*0;adv=adv*0
        return shift,adv,delta,score
    def condition(self,y,x,form,t0=0):
        y=super().condition(y,x,form,t0)
        if not self.calibrated or form>=4:return y
        _,anchor,_=structure(names[form])
        where=[u for u,k in enumerate(layout(names[form])) if t0<=u<x.size(1) and k[2]==1 and k[4]>=0]
        if not where:return y
        w=self.emb.weight
        quality=w[8131:8163].reshape(-1)
        alpha,intercept=w[8163,:2]
        vocab=F.normalize(self.phone,dim=1,eps=.01)
        for u in where:
            y[:,u-t0]+=quality
            if anchor[u]>0:
                score=vocab[x[:,anchor[u]]]@vocab.T
                y[:,u-t0]+=F.logsigmoid(alpha*score+intercept).clamp_min(-3.)
        return y
    def adjust(self,y,adv,form,start=0):
        k,_,_,strength=positions(names[form])
        sl=slice(start,start+y.size(1))
        adjust=adv[:,k[sl]]*strength[sl][None,:,None]
        return y.index_add_(2,ACTIVE,adjust)
    def forward(self,x,c,last=False,extra=False):
        form=int(c[0,0,0])-7900;T=x.size(1)
        stage,starts,opening,_=positions(names[form])
        shift,adv,delta,scores=self.plans(c,x[:,1:1+opening] if T>opening else None)
        raw=self.emb(x)*8
        cue=c[:,:T]
        z=raw+self.recall(raw,form)+(self.emb(cue)*(self.gain*(cue!=0)).unsqueeze(-1)).sum(2)
        # The first stage may include more than one line. Refreshed plan starts with stage 2.
        z=z+shift[:,stage[:T]]
        for i,block in enumerate(self.blocks):
            z=block(z)
            if i==3:z=z+self.attend(z)
        h=self.final(z)
        if T>5:h=self.combine(h,self.val(h[:,1:6].mean(1)).unsqueeze(1))
        start=T-1 if last else 0
        y=self.condition(F.linear(h[:,start:],self.emb.weight),x,form,start)
        y=self.adjust(y,adv,form,start)
        y[:,:,len(VOC):]=-1.e4  # control codes and planner storage are never words
        return (y[:,0] if last else y),((h,scores) if extra else h)
def load4(path='v4.pt'):
    m=Craft()
    m.load_state_dict(torch.load(path,weights_only=True,map_location='cpu'))
    m.calibrated=(Path(path).name!='main.pt')
    return m.eval()
