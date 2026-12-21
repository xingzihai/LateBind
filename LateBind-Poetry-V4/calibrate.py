"""Fit two continuous log-probability corrections to metrical verse on TRAIN only.
V3 phonology, decoder and planner stay fixed. All characters remain possible.
"""
from craft import *
def fit(m):
    torch.manual_seed(61727)
    tags=torch.zeros(8192,30)
    for j,(lev,_) in enumerate(json.loads(Path('rhymes.json').read_text())['诗']):
        tags[ids(lev),j]=1
    bank=corpus()['train']
    ends=[]
    for n in names[:4]:
        x=torch.tensor([ids(t) for t in bank[n]])
        pos=[j for j,k in enumerate(layout(n)) if k[2]==1 and k[4]>=0]
        ends.append(x[:,pos].flatten())
    ys=torch.cat(ends)
    # Bernoulli offset per observed rhyme word, with a symmetric beta prior.
    count=ys.bincount(minlength=8192)
    positive=tags.sum(1)>0
    prior=((count*positive+.5)/(count+1.)).log().clamp_min(-2.8)
    prior[count==0]=-.8
    codes=F.normalize(m.phone.detach(),dim=-1,eps=.01)
    pool=ys[positive[ys]]
    ab=torch.nn.Parameter(torch.tensor([7.,-4.]))
    opt=torch.optim.Adam([ab],lr=.09)
    for k in range(320):
        x=pool[torch.randint(len(pool),(192,))]
        y=pool[torch.randint(len(pool),(192,))]
        sim=codes[x]@codes[y].T
        same=(tags[x]@tags[y].T>0).float()
        valid=x[:,None]!=y[None,:]
        loss=F.binary_cross_entropy_with_logits((ab[0]*sim+ab[1])[valid],same[valid])
        opt.zero_grad();loss.backward();opt.step()
    with torch.no_grad():
        m.emb.weight[8131:8163].copy_(prior.reshape(32,256))
        m.emb.weight[8163,:2].copy_(ab)
    print('samples',len(ys),'words',len(ys.unique()),'calibration',ab.tolist(),loss.item())
if __name__=='__main__':
    torch.set_num_threads(1)
    m=load4('main.pt')
    fit(m)
    torch.save(m.state_dict(),'v4.pt')
