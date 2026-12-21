#!/usr/bin/env python3
"""LateBind-Coder V2 · MUSA 兼容性和训练速度短测。运行 python -u LateBind-S4000.py
默认仅接受 MUSA。--cpu-check 仅供本地验证。不会安装软件、上传数据、启动长训或关闭实例。
训练批次是 zlib 压缩的 JSON 数字数组，包含输入 token 和掩码标签，无需下载或执行样本。
Source: https://github.com/xingzihai/LateBind/tree/coder-v2
Includes tokenized, padded excerpts of NVIDIA OpenCodeInstruct and Google MBPP (Austin et al., 2021),
and generated V2 training tasks. CC BY 4.0 for the source datasets.
https://huggingface.co/datasets/nvidia/OpenCodeInstruct
https://github.com/google-research/google-research/tree/master/mbpp
https://creativecommons.org/licenses/by/4.0/
"""
import sys, time, math, json, zlib, base64
from pathlib import Path

CPU = sys.argv[1:] == ['--cpu-check']
if __name__ == '__main__' and sys.argv[1:] and not CPU:
    raise SystemExit(__doc__)
path = Path('cpu-check.json' if CPU else 's4000-result.json')
report = dict(status='STARTING', backend='cpu-check' if CPU else 'musa', precision='fp32')

def save():
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')

def fail(exc):
    report.update(status='FAIL', error=type(exc).__name__+' '+str(exc)[:1000])
    save()
    print(report['error'], flush=True)
    print('短测失败。请保存',path,'。付费实例需要在控制台关机。',flush=True)

try:
    import torch
    if not CPU:
        import torch_musa
    report['torch']=str(torch.__version__)
except Exception as exc:
    fail(exc)
    raise SystemExit(1)

def plain_attention(q,k,v,attn_mask=None):
    scores=(q @ k.transpose(-2,-1)) * (q.size(-1)**-0.5)
    if attn_mask is not None:
        scores=scores+attn_mask
    return scores.softmax(-1) @ v

import torch.nn.functional as F
from torch import nn
D=320
H=5
HEAD=64
FF=1344
L=5
CONTEXT=2048
V=2444
WINDOW=64
N_PARAMS=7137920
def lin(a,b):return nn.Linear(a,b,bias=False)
def heads(x):return x.reshape(*x.shape[:2],H,HEAD).transpose(1,2)
def flat(x):return x.transpose(1,2).reshape(x.shape[0],-1,D)
class Attention(nn.Module):
    def __init__(self,local):
        super().__init__()
        self.local=local
        self.qkv=lin(D,3*D);self.proj=lin(D,D)
        t=torch.arange(CONTEXT)
        angles=torch.outer(t.float(),10000.**(-torch.arange(0,HEAD,2)/HEAD))
        self.register_buffer('cos',angles.cos(),persistent=False)
        self.register_buffer('sin',angles.sin(),persistent=False)
        t=t[:384]
        age=t[:,None]-t[None,:]
        self.register_buffer('fullmask',torch.zeros_like(age,dtype=torch.float32).masked_fill(age<0,-torch.inf),persistent=False)
        self.register_buffer('mask',torch.zeros_like(age,dtype=torch.float32).masked_fill((age<0)|(age>=WINDOW),-torch.inf),persistent=False)
    def rotate(self,q,offset):
        end=offset+q.size(2)
        if end>CONTEXT:raise ValueError('position limit')
        a,b=q[...,::2],q[...,1::2]
        c,s=self.cos[offset:end].to(q.dtype),self.sin[offset:end].to(q.dtype)
        return torch.stack((a*c-b*s,a*s+b*c),-1).flatten(-2)
    def causal_window(self,t):
        if t<=len(self.mask):return self.mask[:t,:t]
        z=torch.arange(t,device=self.mask.device)
        age=z[:,None]-z[None,:]
        return self.mask.new_zeros((t,t)).masked_fill((age<0)|(age>=WINDOW),-torch.inf)
    def forward(self,x,cache=None):
        q,k,v=map(heads,self.qkv(x).chunk(3,-1))
        offset=cache.get('position',0) if cache is not None else 0
        q,k=self.rotate(q,offset),self.rotate(k,offset)
        if cache is not None:cache['position']=offset+x.shape[1]
        if cache is not None:
            if 'kv' in cache:
                pk,pv=cache['kv']
                k=torch.cat((pk,k),2);v=torch.cat((pv,v),2)
            if self.local:k,v=k[:,:,-WINDOW:],v[:,:,-WINDOW:]
            cache['kv']=(k,v)
            z=plain_attention(q,k,v)
        elif self.local and x.shape[1]>WINDOW:
            t=x.shape[1];z=plain_attention(q,k,v,attn_mask=self.causal_window(t))
        else:z=plain_attention(q,k,v,attn_mask=self.fullmask[:x.shape[1],:x.shape[1]])
        return self.proj(flat(z))
class Recurrence(nn.Module):
    """5 leaky state banks. Train with the triangular form, decode with constant state."""
    def __init__(self):
        super().__init__()
        self.gv=lin(D,2*D);self.proj=lin(D,D)
        decay=torch.tensor([.15,.48,.72,.86,.94])
        self.register_buffer('decay',decay[:,None,None],persistent=False)
        t=torch.arange(384)
        a=(t[:,None]-t[None,:]).clamp_min(0)
        self.register_buffer('kernel',((1-self.decay)*self.decay**a).tril(),persistent=False)
    def weights(self,t):
        if t<=self.kernel.size(-1):return self.kernel[:,:t,:t]
        z=torch.arange(t,device=self.decay.device)
        a=(z[:,None]-z[None,:]).clamp_min(0)
        return ((1-self.decay)*self.decay**a).tril()
    def forward(self,x,cache=None):
        g,v=self.gv(x).chunk(2,-1);v=heads(v)
        if cache is None:
            t=x.shape[1]
            h=self.weights(t)@v
        else:
            h=self.decay*cache.get('h',0)+(1-self.decay)*v
            cache['h']=h
        return self.proj(g.sigmoid()*flat(h))
class Block(nn.Module):
    def __init__(self,late,i):
        super().__init__()
        self.n1=nn.LayerNorm(D);self.n2=nn.LayerNorm(D)
        self.mix=Recurrence() if late and i in (1,2,4) else Attention(late)
        self.fc=lin(D,FF);self.out=lin(FF,D)
    def forward(self,x,cache=None):
        x=x+self.mix(self.n1(x),cache)
        return x+self.out(F.gelu(self.fc(self.n2(x)),approximate='tanh'))
class Model(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in ('late','transformer')
        self.late=kind=='late'
        self.emb=nn.Embedding(V,D)
        self.blocks=nn.ModuleList([Block(self.late,i) for i in range(L)])
        self.final=nn.LayerNorm(D)
        if self.late:
            self.memory=lin(D,D);self.query=lin(D,D);self.bind=lin(D,D)
        for p in self.modules():
            if isinstance(p,(nn.Linear,nn.Embedding)):nn.init.normal_(p.weight,std=.022)
        for b in self.blocks:
            for w in [b.mix.proj,b.out]:nn.init.normal_(w.weight,std=.012)
        assert sum(p.numel() for p in self.parameters())==N_PARAMS
    def slots(self,h,sep,go):
        # Pooled instruction + 5 positions around arguments, without function body.
        t=torch.arange(h.shape[1],device=h.device)[None,:]
        masks=torch.stack(((t>0)&(t<=sep[:,None]//2),(t>sep[:,None]//2)&(t<sep[:,None]),t==sep[:,None],t==go[:,None]),1)
        pooled=F.normalize(masks.to(h.dtype),p=1,dim=-1)@h
        pos=(go[:,None]-torch.arange(1,6,device=h.device)).clamp_min(0)
        args=h.gather(1,pos[...,None].expand(-1,-1,h.size(2)))
        memory=torch.cat((pooled,args),1)
        return heads(self.memory(F.layer_norm(memory,(D,))))
    def read(self,h,m):
        q=heads(self.query(h))
        return self.bind(flat(plain_attention(q,m,m)))
    def forward(self,x,disable=False):
        if x.shape[1]>CONTEXT:raise ValueError("context limit")
        t=torch.arange(x.shape[1],device=x.device)
        h=self.emb(x)
        late=self.late and not disable
        if late:sep=(x==2).long().argmax(1);go=(x==3).long().argmax(1)
        for i,b in enumerate(self.blocks):
            h=b(h)
            if i==1 and late:m=self.slots(h,sep,go)
        if late:
            visible=(t[None,:]>=go[:,None])&(go[:,None]>0)
            h=h+self.read(self.final(h),m)*visible[:,:,None]
        return F.linear(self.final(h),self.emb.weight)

def measure():
    torch.set_num_threads(5)
    if CPU:
        device=torch.device('cpu')
        sync=lambda:None
        report['hardware']='CPU self-check only'
    else:
        backend=getattr(torch,'musa',torch_musa)
        if not backend.is_available():
            raise RuntimeError('无法使用 MUSA，请确认选用了摩尔线程 PyTorch 镜像和 GPU 实例。')
        device=torch.device('musa:0')
        sync=backend.synchronize
        report.update(hardware=str(backend.get_device_name(0)) if hasattr(backend,'get_device_name') else str(device),
                      torch_musa=str(getattr(torch_musa,'__version__','unknown')))
    report.update(params_each=N_PARAMS, status='INITIALIZING', warmups=3, timed_steps=16,
                  batch_tokens=2048, seed=2702, verified_updates={})
    save()
    print(report,flush=True)
    data=json.loads(zlib.decompress(base64.b64decode(DATA)))
    kinds=('late','transformer')
    models={}; opts={}
    for name in kinds:
        torch.manual_seed(2702)
        model=Model(name).to(device).train()
        if not CPU and model.emb.weight.device.type not in ('musa','privateuseone'):
            raise RuntimeError('Wrong device '+str(model.emb.weight.device))
        models[name]=model
        opts[name]=torch.optim.AdamW(model.parameters(),lr=.00065,betas=(.9,.95),
                                     weight_decay=.05,foreach=False)
    total=0.; seen=0; targets=0
    indiv=dict.fromkeys(kinds,0.)
    history=[]
    sync()
    for i,(src,ids,labels) in enumerate(data,-3):
        report.update(status='RUNNING', batch=i+1, source=src)
        save()
        t=time.perf_counter()
        x=torch.tensor(ids,dtype=torch.long)
        y=torch.tensor(labels,dtype=torch.long)
        if x.shape[1]>384: raise ValueError('batch too long')
        if i>=0:
            seen+=int((x!=0).sum())
            targets+=int((y!=-100).sum())
        x=x.to(device); y=y.to(device)
        losses={}
        for name in (kinds if i%2==0 else kinds[::-1]):
            report['model']=name
            m=models[name]; opt=opts[name]
            if i==-3:
                print('首次前向、反向与参数更新',name,flush=True)
                before=m.emb.weight[:8].detach().cpu().clone()
            start=time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss=F.cross_entropy(m(x).flatten(0,1),y.flatten())
            loss.backward()
            g=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False)
            opt.step()
            sync()
            v=float(loss.detach().item())
            if not math.isfinite(v) or not math.isfinite(float(g.item())):
                raise FloatingPointError('non-finite loss or gradients in '+name)
            if i==-3:
                delta=(before-m.emb.weight[:8].detach().cpu()).abs().max().item()
                if not math.isfinite(delta) or delta<=1e-6 or g.item()<=0:
                    raise ValueError('No valid update in '+name)
                report['verified_updates'][name]=delta
            if i>=0: indiv[name]+=time.perf_counter()-start
            losses[name]=round(v,6)
        if i>=0:
            total+=time.perf_counter()-t
            history.append(losses)
        print('warmup '+str(i+4) if i<0 else 'step '+str(i+1)+'/16',losses,flush=True)
    if (seen,targets,len(history))!=(29826,14345,16):
        raise ValueError('Unexpected test batch statistics')
    hours=50e6*total/seen/3600
    report.update(status='CPU_CHECK_OK' if CPU else 'MUSA_SHORT_TEST_OK',
                  tokens_each=seen, supervised_each=targets, pair_seconds=round(total,4),
                  pair_progress_tokens_s=round(seen/total,2), seconds_per_model=indiv,
                  losses=history, reference_cpu_seconds=17.758338)
    if not CPU:
        report.update(relative_to_original_cpu=round(17.758338/total,2),
                      hours_50M_each_estimate=round(hours,3),
                      CNY_at_2_per_hour_estimate=round(hours*2,2))
    report.pop('model',None)
    save()
    print(report['status'], 'pair_seconds',report['pair_seconds'],
          'pair_progress_tokens_s',report['pair_progress_tokens_s'],flush=True)
    if not CPU:
        print('估算两模型各 5000 万 token 纯训练费用约',report['CNY_at_2_per_hour_estimate'],
              '元。短测不覆盖长训、存盘和评测。',flush=True)

def run():
    try:
        measure()
    except Exception as exc:
        fail(exc)
        raise
    print('请保存',path,'。脚本已结束，付费实例还需在控制台关机。',flush=True)

DATA = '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'
if __name__ == '__main__':
    run()
