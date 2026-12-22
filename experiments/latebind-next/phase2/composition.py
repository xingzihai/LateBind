"""Paired short stories. The four user examples remain separate development probes."""
import random,collections,json,itertools
from common import RUN,write,dump,read,digest,key
from shortcuts import OUT,REPORT,UNKNOWN,CONFLICT
from segmentation import prepare
from evaluate import examples
from scenes import NAMES
from tokenizer import BOS,CTX,TURN,Q,A,END
KINDS=['between','split','direction','contain','time','past','edit','conflict','unknown','conditional','list','repeat']
OBJECTS='雨衣 水杯 书 相机 门票 笔 围巾 地图 信封 日记'.split()
PROBES=[
 ('上海在浙江和江苏之间。','上海在哪里？','浙江和江苏之间'),
 ('甲在乙的北面，乙在丙的北面。','甲在丙的什么方向？','北面'),
 ('钥匙在盒子里，盒子在背包里，背包被带到了南京。','钥匙现在在哪里？','南京'),
 ('昨天小明在北京，今天小明去了广州。','昨天的记录应该是什么？','北京'),
 ('我把包裹从海口送到宁波。周末又从宁波寄到济南。','起点和终点分别是什么？','海口和济南')]

def make(kind,x,y,c,d,e,f,obj,novel,r,side,depth):
    # side swaps the relevant role, not the question or the noise pattern.
    if side: x,y=y,x
    if kind=='between':
        if side: x,y=f,x  # replace one endpoint; swapping two endpoints would be semantically invariant
        facts=[f'{c}在{x}和{y}之间。' if not novel else f'在{x}和{y}之间的是{c}。']
        q,a=f'{c}在哪里？',x+'和'+y+'之间'
    elif kind=='split':
        facts=[f'{c}西边紧邻{x}。',f'{c}东边紧邻{y}。']
        if novel: facts=[f'{x}与{c}西侧相邻。',f'{y}与{c}东侧相邻。']
        q,a=f'{c}东西两侧按先东后西排列是哪两处？',y+'和'+x
    elif kind=='direction':
        direction=('北','南','东','西')[r%4]
        opposite={'北':'南','南':'北','东':'西','西':'东'}[direction]
        direct=opposite if side else direction
        chain=[c,e,f,d] if depth==3 else [c,e,d]
        facts=[f'{left}位于{right}以{direct}。' if not novel else f'从{right}向{direct}走可到{left}。'
               for left,right in zip(chain,chain[1:])]
        q,a=f'{c}在{d}的什么方向？',direct+'面'
    elif kind=='contain':
        boxes=['红盒','布袋','大箱'][:depth]
        facts=[f'{u}装在{v}里。' if not novel else f'{v}里装着{u}。' for u,v in zip([obj]+boxes,boxes)]
        facts += [f'{boxes[-1]}被送到{x}。',f'蓝箱被送到{y}。']
        q,a=f'{obj}现在在哪里？',x
    elif kind in ('time','past'):
        facts=[f'昨天{c}在{x}。',f'今天{c}去了{y}。']
        if novel: facts=[f'{c}昨日身处{x}。',f'{c}今日来到{y}。']
        q,a=(f'{c}今天在哪里？',y) if kind=='time' else (f'{c}昨天的记录应该是什么？',x)
    elif kind=='edit':
        facts=[f'原通知说{obj}在{x}。',f'管理员更正说{obj}在{y}。']
        if novel: facts=[f'最早公布的{obj}地点为{x}。',f'修订版把{obj}的位置改为{y}。']
        q,a=f'{obj}实际在哪里？',y
    elif kind=='conflict':
        if side: x,y=y,x
        claim=x if not side else y
        facts=[f'两位同样可信的证人同时报告唯一的{obj}的位置。',f'甲说在{x}。',f'乙说在{claim}。']
        if novel: facts=[f'唯一的{obj}有两份同一时刻同样可靠的记录。',f'一份写{x}。',f'另一份写{claim}。']
        q,a=f'{obj}的位置能确定吗？',CONFLICT if side else x
    elif kind=='unknown':
        if side: x,y=y,x
        facts=[f'{c}昨天去了{x}。',f'{d}今天去了{y}。']
        if not side: facts.append(f'{c}今天到了{e}。')
        elif novel: facts.append(f'没有关于{c}今天行程的消息。')
        q,a=f'{c}今天在哪里？',UNKNOWN if side else e
    elif kind=='conditional':
        if side: x,y=y,x
        facts=[f'{c}现在在{x}。',f'如果今天下雨，明天{c}一定会去{y}。']
        facts+=['今天是否下雨尚不清楚。' if side else '今天下雨了。']
        if novel: facts[1]=f'只要今天下雨，{c}明天就会去{y}。'
        q,a=f'{c}明天会去哪里？',UNKNOWN if side else y
    elif kind=='list':
        facts=[f'{c}从{x}出发。',f'{c}在{e}换车。',f'{c}最后到达{y}。']
        if novel: facts=[f'{c}的起点是{x}。',f'中途经过{e}。',f'终点为{y}。']
        q,a=f'{c}的出发地和目的地分别是哪里？',x+'和'+y
    else:
        facts=[f'{c}把{obj}交给{d}。',f'{d}又把{obj}还给{c}。',f'{c}带着{obj}到了{x}。',f'{d}去了{y}。',f'{x}有座车站。']
        if novel: facts[-3]=f'随后{c}携带它抵达{x}。'
        q,a=f'{obj}最后在哪里？',x
    return facts,q,a

def synthetic(split,count):
    rng=random.Random(dict(train=77001,dev=77002,confirm=77003)[split])
    sets=[sorted(set(map(''.join,itertools.permutations(x,2)))) for x in NAMES]
    # Development mixes held-out and familiar pools. Confirmation uses a third pool.
    for i in range(count):
        kind=KINDS[i%len(KINDS)]
        r=i//len(KINDS)
        pool=0 if split=='train' else (r%2 if split=='dev' else 2)
        # Draw 1,2,3-character names. Each story uses unique entities.
        names=rng.sample(sets[pool],8)
        size=(1,2,2,3)[(r//4)%4]
        if size==1: names=rng.sample(sorted(set(NAMES[pool])),8)
        if size==3: names=[x+rng.choice(NAMES[pool]) for x in names]
        x,y,c,d,e,f,u,v=names
        novel=split=='confirm' or (split=='dev' and (r//2)%2==1)
        obj=rng.choice(OBJECTS)
        depth=rng.choice([2,3])
        noise=[f'{u}喜欢看书。',f'{v}有一座老桥。','天气暖和。',f'{u}和{v}正在听音乐。','学校今天开门。']
        extra=rng.sample(noise,rng.randrange(4))
        salt=rng.randrange(100000000)
        for side in (0,1):
            facts,q,a=make(kind,x,y,c,d,e,f,obj,novel,(r//16+r//4)%4,side,depth)
            order=random.Random(salt)
            if kind in ('time','past','direction','split','contain','unknown'): order.shuffle(facts)
            for sentence in extra: facts.insert(order.randrange(len(facts)+1),sentence)
            text=''.join(facts)
            yield dict(group=f'{split}-{i}',kind=kind,text=text,q=q,a=a,pool=pool,novel=novel,
                       side=side,depth=depth if kind in ('direction','contain') else 1)

def natural(c,split):
    # Prefix chosen before any label lookup. No target-conditioned window.
    rng=random.Random(763)
    rows=list(examples(split))
    rng.shuffle(rows)
    for r in rows:
        t,q=r['text'][:168],r['q']
        if len(c.encode(t))!=len(t) or len(c.encode(q))>64: continue
        y=r['refs'][0]
        if split=='train' and (not y in t or len(y)>16): continue
        yield dict(group=r['doc'],kind='cmrc',text=t,q=q,a=y,refs=r['refs'],side=0)

def encode_row(c,r):
    t,q,y=[c.encode(r[k]) for k in ('text','q','a')]
    assert len(t)==len(r['text'])
    return [BOS,CTX,TURN]+t+[Q]+q+[A],y+[END],len(t)

def build():
    c=prepare('char')
    stats={}
    seen=set()
    for split,count in [('train',15360),('dev',768),('confirm',768)]:
        rows=list(synthetic(split,count))
        # Remove complete groups with collisions before assigning a split.
        groups=collections.defaultdict(list)
        now=set()
        for r in rows: groups[r['group']].append(r)
        rows=[]
        for p in groups.values():
            assert len(p)==2 and p[0]['q']==p[1]['q']
            if p[0]['a']==p[1]['a'] or any(r['text'] in seen for r in p): continue
            if any(r['text'] in now for r in p): continue
            for r in p:
                if len(c.encode(r['text']))!=len(r['text']): raise ValueError([a for a in r['text'] if len(c.encode(a))>1])
                now.add(r['text'])
            rows.extend(p)
        seen.update(now)
        if split=='train':
            natural_rows=list(natural(c,'train'))
            rows+=natural_rows[:2048]
        if split=='dev': rows+=list(natural(c,'tune'))[:256]
        file=OUT/(split+'.jsonl')
        dump(file,rows)
        lengths=collections.Counter()
        total=targets=copy=0
        for r in rows:
            x,y,n=encode_row(c,r)
            total+=len(x)+len(y)-1
            targets+=len(y)
            lengths[len(y)-1]+=1
            copy+=int(r['a'] in r['text'])
        stats[split]=dict(n=len(rows),inputs=total,targets=targets,lengths=lengths,contiguous=copy,
            by_kind=collections.Counter(r['kind'] for r in rows),sha256=digest(file))
        print(split,len(rows),total,targets,copy)
    write(REPORT/'composition.json',stats)
if __name__=='__main__': build()
