from data import *
from craft import *
def step_loss(net,bank,name,bs,mode):
    pool,labels,stages=bank
    idx=torch.randint(len(pool),(bs,))
    y=pool[idx]
    a=labels[idx,:]* (torch.rand(bs,3)<torch.tensor([.57,.45,.28]))
    hints=torch.stack([y[torch.arange(bs),torch.tensor(stage)[torch.randint(len(stage),(bs,))]] for stage in stages],dim=1)
    hints=hints*(torch.rand(bs,4)<.4)
    tags=torch.cat([a,hints],1)
    tags[torch.rand(bs)<.44]=0
    rank=(mode==0 or (mode==2 and name in names[:4]))
    if rank:
        p=stages[3][0]
        if mode==0:
            alt=torch.cat((y[:,:p].roll(1,0),y[:,p:]),1);cut=p
        else:
            x1,x2,x3,x4=y.chunk(4,1)
            alt=torch.cat([x1,x3,x2,x4],1);cut=x1.size(1)
        y=torch.cat((y,alt),0)
        c=neutral(name,2*bs)
    else:c=tensorize(name,tags)
    pred,(h,scores)=net(prefix(y),c,extra=True)
    tokenloss=F.cross_entropy(pred.flatten(0,1),y.flatten(),reduction='none').view_as(y)
    ce=tokenloss[:bs].mean()
    target=torch.stack([(LOOK[y[:bs,t]].sum(1)>0).float() for t in stages],1)
    b=F.binary_cross_entropy_with_logits(scores[-1][:bs],target)+.45*F.binary_cross_entropy_with_logits(scores[1][:bs],target)
    loss=ce+.17*b
    if rank:
        valid=[i for i,k in enumerate(layout(name)) if i>=cut and k[2]>1]
        delta=(tokenloss[:bs,valid]-tokenloss[bs:,valid]).mean(1)
        loss=loss+.055*F.softplus(.24+3.5*delta).mean()
    return loss,ce.item(),b.item()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--steps',type=int,default=1600)
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--budget',type=int,default=512)
    p.add_argument('--lr',type=float,default=.000255)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--stop-at',type=int,help='early checkpoint while preserving the initial cosine schedule')
    args=p.parse_args()
    finish=args.stop_at or args.steps
    torch.set_num_threads(args.threads)
    torch.manual_seed(72199);random.seed(72199)
    m=Craft()
    assert sum(x.numel() for x in m.parameters() if x.requires_grad)==7137920
    print('total parameters',sum(x.numel() for x in m.parameters()),flush=True)
    # Freeze V3's sound parameters. Attention and the language backbone continue to learn.
    for field in ('tone','phone','metre','style'):getattr(m,field).requires_grad_(False)
    def boost(g):
        for a,b in SLICES:g[a:b]*=3.2
        return g
    m.emb.weight.register_hook(boost)
    group=collections.defaultdict(list)
    for k,v in m.named_parameters():
        if not v.requires_grad:continue
        factor={'mix':3.,'scene.weight':2.,'emb.weight':1.28}.get(k,1.)
        group[factor].append(v)
    opt=torch.optim.AdamW([dict(params=v,factor=k) for k,v in group.items()],lr=args.lr,weight_decay=.02,betas=(.9,.98),fused=True)
    step=0;elapsed=0;tokens=0;best=999.;seen=collections.Counter();beststep=0
    if args.resume:
        ck=torch.load('last.pt',weights_only=True,map_location='cpu')
        m.load_state_dict(ck['model'] if 'model' in ck else torch.load('main.pt',weights_only=True,map_location='cpu'))
        opt.load_state_dict(ck['optimizer'])
        step=ck['step'];elapsed=ck['elapsed'];tokens=ck['tokens'];best=ck['best'];beststep=ck['beststep']
        seen.update(ck['seen']);random.setstate(ck['python']);torch.set_rng_state(ck['torch'])
    else:
        m.initialize()
        Path('config.json').write_text(json.dumps(vars(args),indent=2))
    bank,valid=banks()
    # Use only complete pieces for planning and ordering.
    x,a,z=bank[names[0]]
    length=(len(x)-67377)//5
    bank[names[0]]=x[:length],a[:length],z
    start=time.monotonic()-elapsed
    weights=[22,23,11,10,6,5,5,5,3,4,1.1,1.1,1]
    totals=0;bridges=0;num=0
    with open('log.csv','a' if args.resume else 'w',buffering=1) as stream:
        w=csv.writer(stream)
        if not args.resume:w.writerow('step tokens seconds train_loss plan_loss val_loss char_loss char_top1 punc_top1'.split())
        while True:
            if (num or not args.resume) and (step in (0,50,100) or step%200==0 or step==finish):
                metrics=evaluate(m,valid)
                secs=time.monotonic()-start
                row=[step,tokens,round(secs,2),totals/num if num else '',bridges/num if num else '',*metrics]
                print(row,flush=True);w.writerow(row)
                if step and metrics[1]<best:
                    best=metrics[1];beststep=step;torch.save(m.state_dict(),'best.tmp');os.replace('best.tmp','main.pt')
                if step:
                    torch.save(dict(model=m.state_dict(),optimizer=opt.state_dict(),step=step,elapsed=secs,tokens=tokens,best=best,beststep=beststep,seen=dict(seen),python=random.getstate(),torch=torch.get_rng_state()),'last.tmp');os.replace('last.tmp','last.pt')
                    Path('seen.json').write_text(json.dumps(seen,ensure_ascii=False,indent=2))
                totals=0;bridges=0;num=0
            if step>=finish:break
            name=random.choices(names,weights)[0]
            bs=max(3,round(args.budget/bank[name][0].shape[1]))
            m.train()
            for g in opt.param_groups:g['lr']=args.lr*g['factor']*min((step+1)/80,1)*(.12+.88*(1+math.cos(math.pi*step/args.steps))/2)
            opt.zero_grad(set_to_none=True)
            loss,ce,b=step_loss(m,bank[name],name,bs,step%6)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True)
            opt.step();tokens+=bs*bank[name][0].shape[1];totals+=ce;bridges+=b;num+=1;step+=1;seen[name]+=bs
            if step%50==0:print('training',step,totals/num,round(time.monotonic()-start,2),flush=True)
