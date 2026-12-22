"""Factorial interventions. Labels come from latent roles, never model input."""
import itertools, random, re
from scenes import NAMES, UNKNOWN, CONFLICT
from shortcuts import train, shift, original
from common import key, write, dump, digest
from shortcuts import OUT,REPORT

def pool(chars):
    return sorted({a+b for a,b in itertools.permutations(chars,2)})

def original_rows():
    for s,docs in original().items():
        for idx,d in enumerate(docs):
            for mode,t in [('base',d['text']),('shift',shift(d['text']))]:
                for i,(q,a) in enumerate(d['qa']):
                    yield ['legacy-'+s,mode,idx,i,d['kind'],t,q,a]

def crossing():
    text='|'.join(t for t,q,a in train())
    old=[x for x in pool(NAMES[0]) if x in text]
    new=[x for x in pool(NAMES[1]) if x not in text]
    assert not set(old)&set(new)
    # Identical roles, conditions, objects and angles in all four cells.
    for names,p in [('F',old),('N',new)]:
        for form in 'FN':
            for j in range(160):
                rng=random.Random(34651+j)
                a,b,c,d,e,f,g,h=rng.sample(p,8)
                obj=['书','地图','围巾','水杯','日记','笔','相机','雨衣','门票','信封'][j//4%10]
                n=f'{e}有一座老桥。'
                known=form=='F'
                kind=['时间','修正','次序','冲突'][j%4]
                if kind=='时间':
                    t=(f'昨天{c}在{a}，今天{c}在{b}。' if known else f'{c}今天到了{b}。昨晚还在{a}。')
                    qa=[(f'{c}今天在哪？',b),('昨天呢？',a),('明天会在哪里？',UNKNOWN)]
                elif kind=='修正':
                    t=(f'告示说{obj}在{a}，管理员更正为{b}。' if known else f'原通知误称{obj}在{a}，更正后为{b}。')
                    qa=[(f'{obj}实际在哪？',b),('原先公布的地点呢？',a),('谁把它放在那里的？',UNKNOWN)]
                elif kind=='次序':
                    t=(f'{b}在{a}和{c}之间。' if known else f'从{a}到{c}，中途只经过{b}。')
                    qa=[('居中的地点是哪里？',b),(f'{c}在{a}东边吗？',UNKNOWN),(f'{a}与{c}之间是哪一处？',b)]
                else:
                    choice=a if j//4%2 else b
                    t=(f'甲和乙同样可靠。甲说{obj}此刻在{a}。乙说它此刻在{choice}。' if known else
                       f'两份同样可信的记录同时标注同一个{obj}。第一份写{a}，第二份写{choice}。')
                    qa=[(f'{obj}究竟在哪？',CONFLICT if choice!=a else a),('第一条信息给出哪里？',a),('第二条呢？',choice)]
                def record(tag,story,questions):
                    for k,(q,y) in enumerate(questions):
                        assert y in (UNKNOWN,CONFLICT) or y in story
                        yield [names+form,tag,j,k,kind,story,q,y]
                base=n+t if kind=='冲突' else t+n
                yield from record('base',base,qa)
                yield from record('shift',t+n if kind=='冲突' else n+t,qa)
                def sub(s): return s.replace(a,'#').replace(b,a).replace('#',b).replace(c,d)
                yield from record('rename',sub(base),[(sub(q),sub(y)) for q,y in qa])
                # Keep facts contiguous. Insert several independent sentences before/after.
                noise=[f'{f}今年种了花。',f'{g}今天没有上班。',f'{h}在看书。',f'学校门口有一棵树。','外面风很大。']
                extras=rng.sample(noise,rng.randint(1,5))
                cut=rng.randrange(len(extras)+1)
                yield from record('insert',''.join(extras[:cut])+base+''.join(extras[cut:]),qa)
                if kind not in ('时间','修正'): continue
                # All interventions below use two independent explicit time/notice roles.
                if kind=='时间':
                    alt=[(f'今天{c}身处何处？',b),('昨天所在的地方是哪里？',a),('明天的位置呢？',UNKNOWN)]
                    order=f'今天{c}在{b}。昨天{c}在{a}。' if known else f'昨晚{c}还在{a}。{c}今天到了{b}。'
                    lost=f'昨天{c}在{a}。'
                else:
                    alt=[(f'更正后{obj}的位置是哪里？',b),('更正前写的是哪里？',a),('是谁放的？',UNKNOWN)]
                    order=f'管理员更正为{b}。原告示说{obj}在{a}。'
                    lost=f'原通知误称{obj}在{a}。'
                yield from record('paraphrase',base,alt)
                yield from record('reorder',order+n,qa)
                yield from record('replace',base.replace(b,d),[(qa[0][0],d),*qa[1:]])
                swapped=base.replace(a,'#').replace(b,a).replace('#',b)
                assert sorted(swapped)==sorted(base)
                yield from record('swap',swapped,[(qa[0][0],a),(qa[1][0],b),qa[2]])
                yield from record('offset',f'{h}今天休息。'+t+f'{g}在公园里散步。'+n,qa)
                yield from record('decoy',base+f'{f}今天去了{g}。',qa)
                yield from record('delete',lost+n,[(qa[0][0],UNKNOWN),*qa[1:]])

def build():
    rows=list(original_rows())+list(crossing())
    assert len(set(tuple(r[:4]) for r in rows))==len(rows)
    from segmentation import prepare
    c=prepare('char')
    for s in set(t for *_,t,q,y in rows):
        if len(c.encode(s))!=len(s): raise ValueError([i for i in s if len(c.encode(i))>1])
    path=OUT/'diagnostics.jsonl'
    dump(path,rows)
    out=dict(n=len(rows),sha256=digest(path),unique_prompts=len(set((r[-3],r[-2]) for r in rows)))
    write(REPORT/'diagnostics.json',out)
    print(out)

if __name__=='__main__': build()
