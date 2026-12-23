"""Optional graph replay for the FP32 training step. No capture of the optimizer.
Persistent inputs, gradients and stats are separate from the shared workspace.
"""
import math
from run38 import *
import core38
from product38 import product

def configure():
    # Match the historical attention backend in the matched updates.
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)

class Replay:
    def __init__(self,m,opt):
        self.net=m
        self.opt=opt
        self.stream=torch.cuda.Stream()
        self.owner=torch.cuda.current_stream()
        self.pool=torch.cuda.graph_pool_handle()
        self.scalar=torch.zeros((),device='cuda')
        self.params=tuple(m.parameters())
        self.grad=[torch.empty_like(p) for p in self.params]
        self.stats=torch.empty(2,device='cuda')
        self.recs={}
        self.calls=0

    def backward(self,x,y):
        z=forward(self.net,x,self.scalar)
        ce=F.cross_entropy(z.flatten(0,1),y.flatten())
        ce.backward()
        gn=torch.nn.utils.clip_grad_norm_(self.params,1.,error_if_nonfinite=False)
        self.stats.copy_(torch.stack((ce.detach(),gn.detach())))
        for target,p in zip(self.grad,self.params,strict=True):target.copy_(p.grad)

    def __call__(self,x,y,lr,g):
        assert self.owner==torch.cuda.current_stream()
        assert x.shape==y.shape and x.dtype==y.dtype==torch.long and x.is_cuda and y.is_cuda
        key=tuple(x.shape)
        self.scalar.fill_(g)
        original=core38.prefix
        core38.prefix=product
        self.opt.zero_grad(set_to_none=True)
        if self.calls<4:
            self.stream.wait_stream(self.owner)
            with torch.cuda.stream(self.stream):self.backward(x,y)
            self.owner.wait_stream(self.stream)
        else:
            if key not in self.recs:
                assert torch.cuda.mem_get_info()[0]>2*2**30
                graph=torch.cuda.CUDAGraph()
                bx,by=torch.empty_like(x),torch.empty_like(y)
                with torch.cuda.graph(graph,stream=self.stream,pool=self.pool):
                    self.backward(bx,by)
                self.net.zero_grad(set_to_none=True)
                self.recs[key]=(graph,bx,by)
            graph,bx,by=self.recs[key]
            bx.copy_(x)
            by.copy_(y)
            graph.replay()
        core38.prefix=original
        ce,gn=self.stats.tolist()
        if not math.isfinite(ce) or not math.isfinite(gn):raise FloatingPointError((ce,gn))
        for p,d in zip(self.params,self.grad,strict=True):p.grad=d
        self.opt.param_groups[0]['lr']=lr
        self.opt.step()
        self.calls+=1
        return ce,gn

def verify(k,packed):
    m=make(k,3800,'cuda')
    reference=make(k,3800,'cuda')
    opt=optimizer(m)
    base=optimizer(reference)
    replay=Replay(m,opt)
    errors=[]
    for i in range(16):
        x,y=packed[i%3]
        g=[0.,.125,2.,.875,1.5,0.,2.][i%7] if k=='CR' else gain(k,i/16) if k.startswith('C') else 0.
        lr=.00012
        ref=update(reference,base,x,y,lr,g)
        val=replay(x,y,lr,g)
        def delta(grad):
            return max(torch.stack([(a.grad-b.grad if grad else a.detach()-b.detach()).abs().max()
                            for a,b in zip(m.parameters(),reference.parameters())]).tolist())
        row=dict(step=i,g=g,ce=val[0],norm=val[1],loss_err=abs(val[0]-ref[0]),norm_err=abs(val[1]-ref[1]),
                 grad_err=delta(True),param_err=delta(False))
        errors.append(row)
        if max(row[name] for name in ('loss_err','norm_err','grad_err','param_err'))!=0:
            print(k,row,flush=True)
            break
    return errors

if __name__=='__main__':
    configure()
    c=codec('data')
    samples=suite('train')
    packed=[]
    for n in (128,144,160):
        tasks=[c.pair(r) for r in samples[:256] if len(c.pair(r)[0])-1<=n][:4096//n]
        packed.append(tuple(v.cuda() for v in pack(tasks,n)))
    for k in sys.argv[1:]:
        result=verify(k,packed)
        dump('parity-'+k+'.json',result)
        print(k,result[-1],flush=True)
