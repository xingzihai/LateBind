"""Complete held-out evaluation. No test-derived keywords, sentiment or rhyme IDs enter the network."""
from generate import *
import csv
from time import perf_counter

def rounded(x):return {k:round(float(v),7) for k,v in x.items()}
def voccopy(name,db):
    training=[s for g in db['train'].values() for s in g]
    training+=[''.join(VOC[t] for t in row) for row in np.load('replay.npz')['x']]
    return set(training),set(ln for t in training for ln in re.findall(r'[一-鿿]{5,}',t))
def classify(s,name,whole,lines):
    sequence=layout(name)
    ok=(len(s)==len(sequence) and all((bool(re.fullmatch('[一-鿿]',ch)) if left else ch==p) for ch,(_,_,left,p,*_) in zip(s,sequence)))
    segments=re.findall('[一-鿿]+',s);rhyme=False
    if ok:
        matches={};enders=collections.defaultdict(list)
        for i,seg in enumerate(segments):
            group,tone=rule(name,i)
            if group<0:continue
            gs=set(groups(name,tone).get(seg[-1],[]))
            if group not in matches:matches[group]=gs
            else:matches[group]&=gs
            enders[group].append(seg[-1])
        rhyme=all(matches.values())
        if genre(name)=='诗':rhyme=rhyme and len(set(enders[0]))==len(enders[0])
    pairs=re.findall(r'(?=([一-鿿]{2}))',s)
    overlap=[seg for seg in segments if len(seg)>=5 and seg in lines]
    return [int(ok),int(rhyme),int(len(pairs)!=len(set(pairs))),int(s in whole),int(bool(overlap))]
def group_stats(samples,whole,lines):
    arr=np.asarray([classify(s,n,whole,lines) for n,s in samples])
    return dict(n=len(arr),**dict(zip(['form_ok','rhyme_ok','dup_pair','whole_match','any_line_match'],arr.sum(0).tolist())))
def write_csv(path,rows):
    with open(path,'w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerows(rows)
TONE={c:1 for c in set(BOOK['平'])-set(BOOK['仄'])}
TONE.update({c:-1 for c in set(BOOK['仄'])-set(BOOK['平'])})
def tone_tests(samples):
    counts=collections.Counter()
    for n,s in samples:
        lines=re.findall('[一-鿿]+',s)
        if list(map(len,lines))!=FORMS[n][0]:continue
        def check(a,b,isSame,kind):
            counts[kind+'_all']+=1
            if a not in TONE or b not in TONE:return
            counts[kind+'_n']+=1
            if (TONE[a]==TONE[b])==isSame:counts[kind+'_ok']+=1
        for i,row in enumerate(lines):
            for j in range(1,len(row),2):
                if j>=3:check(row[j-2],row[j],False,'within')
                if i:check(lines[i-1][j],row[j],i%2==0,'between')
    return dict(counts)
@torch.inference_mode()
def endings(m,db,split='test'):
    # Compare paired endings under true vs exchanged context. Exclude every line-final character.
    out={};records=[['体裁','原作','替换前文后的文本','汉字数','汉字损失和','命中','收尾非句末字数','原作收尾损失和','换前文收尾损失和']]
    for name in names[:12]:
        works=db[split][name]
        x=torch.tensor([ids(t) for t in works])
        ix=layout(name)
        cut=next(t for t,k in enumerate(ix) if k[5]==3)
        keep=[t for t,k in enumerate(ix) if k[5]==3 and k[2]>1]
        char=[t for t,k in enumerate(ix) if k[2]>0]
        other=x.clone();other[:,:cut]=x.roll(1,0)[:,:cut]
        rows=[]
        for a,b in zip(x.split(16),other.split(16)):
            data=torch.cat((a,b))
            p=m(prefix(data),neutral(name,len(data)))[0]
            z=F.cross_entropy(p.flatten(0,1),data.flatten(),reduction='none').view(data.shape)
            orig=z[:len(a)];swap=z[len(a):]
            matches=(p[:len(a)].argmax(-1)==a)
            rows.extend(zip(orig[:,char].sum(1).tolist(),matches[:,char].sum(1).tolist(),orig[:,keep].sum(1).tolist(),swap[:,keep].sum(1).tolist()))
        for i,(loss,hits,real,fake) in enumerate(rows):
            records.append([name,works[i],works[i-1][:cut]+works[i][cut:],len(char),loss,hits,len(keep),real,fake])
        out[name]=summarize(records[-len(rows):])
    out['总体']=summarize(records[1:])
    return out,records
def summarize(rows):
    n=sum(r[3] for r in rows);k=sum(r[6] for r in rows)
    return dict(n=len(rows),characters=n,char_loss=sum(r[4] for r in rows)/n,hit=sum(r[5] for r in rows)/n,
          tail_loss=sum(r[7] for r in rows)/k,tail_count=k,matched=sum(r[7]<r[8] for r in rows),gap=sum(r[8]-r[7] for r in rows)/k)
