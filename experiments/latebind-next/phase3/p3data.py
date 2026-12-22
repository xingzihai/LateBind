"""Phase III locked generator. Nothing in this module reads predictions."""
from common import ROOT,RUN,digest,read,dump,write,key
from collections import Counter
from segmentation import prepare
import itertools,random,json,unicodedata,os
from pathlib import Path

DIR=ROOT/'phase3'
REP=DIR/'reports'
OUT=Path(os.environ.get('LB3_RUN',ROOT/'runs/phase3')).resolve()
SEEDS={'train':731111,'dev':743333,'confirm':759991}
PEOPLE=[a+b for a in '林江松吴陈张苏马' for b in '明晴青月']
CITIES='北京 上海 广州 南京 杭州 武汉 济南 长沙 成都 合肥 宁波 天津 苏州 青岛 无锡 福州 兰州 西安 重庆 深圳 郑州 洛阳 昆明 泉州 厦门 温州 南昌 桂林 贵阳 太原 长春 大连 沈阳 海口 珠海 银川 西宁 台北 南宁'.split()
NOISE='小东 小南 小西 小北'.split()
PANELS='same novel reverse shared third alias pronoun verb neutral yesterday'.split()
FORMS=['昨天{}在{}，今天{}在{}。','{}昨天在{}，{}今天在{}。','昨天{}去了{}，今天{}去了{}。','昨日{}在{}，今日{}在{}。','{}昨日去了{}，{}今日去了{}。']
def norm(s):
    return ''.join(c for c in unicodedata.normalize('NFKC',s) if c.isalnum())
def ask(x,style=0):
    return f'今天{x}在哪？' if style else f'{x}今天在哪？'

def clusters(split):
    rng=random.Random(SEEDS[split])
    n=1024 if split=='train' else 256
    # Independent cycles balance 32 names and the identity of the first person.
    pair=[]
    for i in range(n//32):
        order=list(range(32))
        rng.shuffle(order)
        a=rng.randrange(1,8)
        b=rng.randrange(1,4)
        for j in order:
            u=PEOPLE[j]
            v=PEOPLE[(j//4+a)%8*4+(j%4+b)%4]
            shared=PEOPLE[j//4*4+(j%4+b)%4] if i%2==0 else PEOPLE[(j//4+a)%8*4+j%4]
            pair.append((u,v,shared))
    rng.shuffle(pair)
    def balanced(k):
        a=[i%k for i in range(n)]
        rng.shuffle(a)
        return a
    form,select,card,gaps,third,orient=[balanced(k) for k in (4,2,2,3,3,2)]
    for i,(u,v,shared) in enumerate(pair):
        people=[u,v,rng.choice([p for p in PEOPLE if p not in (u,v,shared)])]
        city=rng.sample(CITIES,8)
        yield dict(people=people,shared=shared,city=city,form=form[i]+1,
                   select=select[i],style=card[i],gap=gaps[i],third=third[i],orient=orient[i],noise=rng.randrange(4))
def render(d,panel,mirror,swap):
    u,v,w=d['people']
    if panel=='shared': v=d['shared']
    names=[u,v,w]
    old=d['city'][2:5]
    if panel=='yesterday': old[0:2]=d['city'][6:8]
    here=[d['city'][swap],d['city'][1-swap],d['city'][5]]
    alias=['小甲','小乙']
    if d['orient']: alias.reverse()
    order=[mirror,1-mirror]
    if panel=='third': order.insert(d['third'],2)
    sentences=[]
    for k in order:
        p,a,b=names[k],old[k],here[k]
        if panel=='reverse': s=f'今天{p}在{b}，昨天{p}在{a}。'
        elif panel=='verb':
            word=['去了','抵达','动身前往','赶到了'][d['form']-1]
            s=f'昨天{p}在{a}，今天{p}{word}{b}。'
        elif panel=='pronoun': s=f'昨天{p}在{a}，今天他在{b}。'
        elif panel=='alias': s=f'{p}又名{alias[k]}。昨天{alias[k]}在{a}，今天{alias[k]}在{b}。'
        else:
            f=d['form'] if panel in ('novel','neutral','yesterday') else 0
            s=FORMS[f].format(p,a,p,b)
        sentences.append(s)
    z=NOISE[(d['noise']+int(panel=='neutral'))%4]
    sentences.insert(d['gap'],f'{z}喜欢看书。')
    return ''.join(sentences),names,here
def train_rows(data,arm):
    out=[]
    for i,d in enumerate(data):
        for m,s in itertools.product(range(2),repeat=2):
            text,who,loc=render(d,'same',m,s)
            for typ in (0,1):
                pos={'A':0,'B':typ^d['style']^s,'C':d['select']}[arm]
                j=pos^m
                out.append((text,ask(who[j],typ),loc[j],i,m,s,typ,pos,j))
    return out

def records(data,panel):
    for i,d in enumerate(data):
        for m,s in itertools.product(range(2),repeat=2):
            t,n,y=render(d,panel,m,s)
            for j in range(3 if panel=='third' else 2):
                yield (t,ask(n[j]),y[j],i,m,s,j,n,y)

def summary(data,arm,c):
    rows=train_rows(data,arm)
    names=Counter(); answers=Counter(); position=Counter()
    templates=Counter(); total=0
    for t,q,y,i,m,s,k,p,j in rows:
        assert t.count(y)==1 and len(c.encode(t))==len(t) and len(c.encode(q))==7
        names[data[i]['people'][j]]+=1
        answers[y]+=1
        position[t.index(y)]+=1
        templates[f'{k}-{p}']+=1
        total+=len(t)+len(q)+4
    assert len(set(names.values()))==1
    assert len(rows)==len({(norm(t),norm(q)) for t,q,*_ in rows})==8192
    return dict(inputs=total,labels=2*len(rows),questions=len(rows),names=names,answers=answers,positions=position,
         query_by_position=templates,duplicates=0,distinct_texts=len({r[0] for r in rows}),
         text_order_hash=key(json.dumps([r[0] for r in rows])),triples_hash=key(json.dumps([r[:3] for r in rows])))
def generate():
    OUT.mkdir(exist_ok=True,parents=True)
    seen=set(); stats={}
    c=prepare('char')
    for split in SEEDS:
        data=list(clusters(split))
        seen_here=set()
        for i,d in enumerate(data):
            # Reject shared unordered people + destination pairs across partitions.
            k=tuple(sorted(d['people'][:2])+sorted(d['city'][:2])+sorted(d['city'][2:4]))
            assert k not in seen
            seen_here.add(k)
        split_stats={}
        for p in (['same'] if split=='train' else PANELS):
            answers=Counter();names=Counter();positions=Counter()
            dups=set()
            for t,q,y,i,m,s,j,n,loc in records(data,p):
                assert len(t)==len(c.encode(t)) and len(c.encode(q))==7,(t,q)
                assert len(set(n))==len(set(loc))==3 and all(t.count(a)==1 for a in loc[:2])
                assert y==loc[j] and t.count(y)==1
                k=norm(t)
                assert k not in seen
                seen_here.add(k)
                assert (k,q) not in dups
                dups.add((k,q))
                if j<2:
                    names[q[:2]]+=1; answers[y]+=1
                    positions[int(t.index(y)>t.index(loc[1-j]))]+=1
            assert len(set(names.values()))==len(set(positions.values()))==1
            split_stats[p]=dict(unique_inputs=len(dups),balanced_name_count=max(names.values()),positions=positions)
        seen.update(seen_here)
        out=OUT/(split+'.jsonl')
        if out.exists(): assert data==list(read(out))
        else: dump(out,data)
        stats[split]=dict(clusters=len(data),groups=2*len(data),seed=SEEDS[split],sha256=digest(out),panels=split_stats)
    summaries={a:summary(list(clusters('train')),a,c) for a in 'ABC'}
    for k in ['names','answers','inputs','labels','text_order_hash','duplicates']:
        assert summaries['A'][k]==summaries['B'][k]==summaries['C'][k],k
    assert summaries['B']['query_by_position']==summaries['C']['query_by_position']
    write(REP/'data.json',dict(splits=stats,train=summaries,source=digest(Path(__file__)),vocab=digest(RUN/'vocab.json')))
    print('locked',[(k,v['inputs'],v['query_by_position']) for k,v in summaries.items()])
def get(split):
    path=OUT/(split+'.jsonl')
    ref=json.loads((REP/'data.json').read_text())
    assert digest(path)==ref['splits'][split]['sha256'] and digest(Path(__file__))==ref['source']
    assert digest(RUN/'vocab.json')==ref['vocab']
    return list(read(path))
if __name__=='__main__': generate()
