from pathlib import Path as P
v=P('src/LateBind-Coder-V3');b=v.parent/'LateBind-Coder-V2'
def change(p,edits,out=None):
 s=p.read_text()
 for a,z in edits:
  assert a in s,a
  s=s.replace(a,z)
 (out or p).write_text(s)
change(b/'model.py',[('        if cache is None:\n            t=x.shape[1]\n            h=self.weights(t)@v','''        mode=getattr(self,'timing','post')
        if cache is None:
            t=x.shape[1]
            h=self.weights(t)@v
            if mode!='post':
                h=F.pad(h[:,:,:-1],(0,0,1,0))'''),("            h=self.decay*cache.get('h',0)+(1-self.decay)*v\n            cache['h']=h","""            prev=cache.get('h',None)
            h=self.decay*(0 if prev is None else prev)+(1-self.decay)*v
            cache['h']=h
            if mode!='post':h=torch.zeros_like(v) if prev is None else prev
        if mode=='scaled':h=self.decay*h""")])
for p in [b/'infer.py',v/'ragged34.py']:
 change(p,[('            h=h+op.proj(g.sigmoid()*flat(v))',"""            mode=getattr(op,'timing','post')
            if mode!='post':v=F.pad(v[:,:,:-1],(0,0,1,0))
            if mode=='scaled':v=op.decay*v
            h=h+op.proj(g.sigmoid()*flat(v))""")])
p=v/'plan34.py'
p.write_text(p.read_text().split('def model(kind):')[0]+'''
class AuxT(Model):
    def __init__(self):
        super().__init__('transformer')
        self.register_buffer('invalid',torch.arange(WIDTH)[None,:]>=torch.tensor(list(map(len,VOCABS)))[:,None],persistent=False)
    def forward(self,x,disable=False):
        h=self.emb(x)
        for j,b in enumerate(self.blocks):
            h=b(h)
            if j==1 and self.training:
                go=(x==3).long().argmax(1)
                pos=torch.arange(x.size(1),device=x.device)
                mask=((pos>0)&(pos<=go[:,None]))[:,None,None,:]
                q=F.layer_norm(self.emb.weight[-N:],(D,))[None].expand(x.size(0),-1,-1)
                z=heads(F.layer_norm(h,(D,)))
                v=flat(F.scaled_dot_product_attention(heads(q),z,z,attn_mask=mask))
                self.plan_logits=F.linear(F.layer_norm(v+.2*q,(D,)),self.emb.weight[-N-WIDTH:-N]).float().masked_fill(self.invalid,-1.e4)
        return F.linear(self.final(h),self.emb.weight)

def model(kind):
    if kind=='Taux':return AuxT()
    if kind in ('transformer','base'):return Model('late' if kind=='base' else kind)
    if kind in ('late','S','noloss'):return PlanModel(kind!='noloss',kind)
    assert kind in ('pre9','pre17','scaled9','scaled17')
    m=PlanModel() if kind.endswith('17') else Model('late')
    for b in m.blocks:
        if hasattr(b.mix,'decay'):b.mix.timing='pre' if kind.startswith('pre') else 'scaled'
    return m
''')
change(v/'train34.py',[('from plan34 import PlanModel','from plan34 import PlanModel,AuxT,model'),('if isinstance(net,PlanModel) and net.supervise:', 'if isinstance(net,AuxT) or (isinstance(net,PlanModel) and net.supervise):'),("kinds=('late','transformer','base','noloss') if a.pilot else ('late','transformer')","kinds=('late','transformer')+tuple(a.extra)"),("if a.pilot:\n        nets['base'],opt['base']=baseline,opt['late']\n    for k in (('late','noloss') if a.pilot else ('late',)):\n        net=PlanModel(supervise=(k=='late')).to('cuda')\n        net.load_state_dict(baseline.state_dict(),strict=True)","""for k in ('late',*a.extra):
        net=model(k).to('cuda')
        net.load_state_dict((nets['transformer'] if k=='Taux' else baseline).state_dict(),strict=True)"""),("    a=p.parse_args()", "    p.add_argument('--extra',nargs='+',required=True)\n    a=p.parse_args()")],v/'train36.py')
change(v/'verify34.py',[("from train34","from train36")])
change(v/'grade34.py',[("models=list(KINDS)+(['base','noloss'] if run.startswith('seed-') else [])","models=json.loads((root/'arms.json').read_text())")])

