"""Controlled minimal pairs. All test-like splits here are development diagnostics."""
import random, itertools
from common import RUN, dump, write, digest

NAMES = ['安林青竹河川阳云桥帆月松柳泉山海谷林星湖花南', '雨桐兰洲霜溪光岚塔城湾亭泽露梅杏水田风石', '夏秋桂杉汀虹雪春潮树草宁静波远新枫沙塘岛榆']
FORMS = ('次序','转移','时间','条件','修正','链条','指代','冲突')
UNKNOWN='信息不足'
CONFLICT='证据冲突'

def cases(split, count, seed):
    r=random.Random(seed)
    i=['train','tune','challenge'].index(split)
    names=sorted({a+b for a,b in itertools.permutations(NAMES[i],2)})
    def phrase(*options):
        return options[i]
    used=set()
    for n in range(count):
        kind=FORMS[n%len(FORMS)]
        depth=([1,2,3,4],[2,3,4],[6,8,12])[i][(n//len(FORMS))%3 if i else (n//len(FORMS))%4]
        while True:
            u=tuple(r.sample(names,5))
            if u not in used: break
        used.add(u)
        a,b,c,d,e=u
        obj=r.choice(['书','笔','相机','门票','水杯','雨衣','地图','围巾','信封','日记'])
        noise=r.choice([f'今天{e}下了雨。',f'{e}今天休息。',f'{e}有一座老桥。'])
        who=r.randrange(2)
        why=r.randrange(2)
        for flip in (0,1):
            x,y=(a,b) if who==flip else (b,a)
            do=why==flip
            scene_depth=0
            if kind=='次序':
                story=phrase(f'{x}在{y}和{c}之间。',f'从{y}到{c}，中途只经过{x}。',f'{y}、{x}、{c}沿直线依次排列。')
                q=[('居中的地点是哪里？',x), (f'{c}在{y}东边吗？',UNKNOWN),(f'{y}与{c}之间是哪一处？',x)]
            elif kind=='转移':
                story=phrase(f'{c}在{x}，{obj}交给了{c}。',f'{c}在{x}拿到了{obj}。',f'{obj}由身处{x}的{c}收下。')
                story+=f'纸条记下{obj}的位置。随后{c}带着它去了{y}。'
                q=[(f'{obj}现在在哪？',y),('纸条上记的是哪里？',x),(f'{obj}是谁拿着？',c)]
            elif kind=='时间':
                story=phrase(f'昨天{c}在{x}，今天{c}在{y}。',f'{c}今天到了{y}。昨晚还在{x}。',f'目前{c}身处{y}。往前推一天，他待在{x}。')
                q=[(f'{c}今天在哪？',y),('昨天呢？',x),('明天会在哪里？',UNKNOWN)]
            elif kind=='条件':
                fact=phrase('下雨了','已经开始下雨','确实下起雨来') if do else phrase('还没有天气消息','天气如何没人知道','尚未收到天气预报')
                story=f'{c}现在在{a}。如果今天下雨，明天{c}一定会去{b}。今天{fact}。'
                q=[('明天会去哪？',b if do else UNKNOWN),('现在在哪？',a),('后天在哪？',UNKNOWN)]
            elif kind=='修正':
                story=phrase(f'告示说{obj}在{x}，管理员更正为{y}。',f'原通知误称{obj}在{x}，更正后为{y}。',f'{obj}其实存放在{y}，公告上的{x}写错了。')
                q=[(f'{obj}实际在哪？',y),('原先公布的地点呢？',x),('谁把它放在那里的？',UNKNOWN)]
            elif kind=='链条':
                scene_depth=depth
                boxes=[str(t+1)+'号箱' for t in range(depth)]
                if i==2: boxes=boxes[::-1]
                edges=[phrase(f'{l}放进{h}。',f'{h}装着{l}。',f'{l}被收进{h}里。') for l,h in zip([obj]+boxes,boxes)]
                if i==1: edges.reverse()
                story=''.join(edges)+f'{boxes[-1]}从{x}运抵{y}。'
                q=[(f'{obj}最后在哪座城市？',y),('从哪里出发？',x),(f'{obj}直接放在哪个箱？',boxes[0])]
            elif kind=='指代':
                story=phrase(f'{c}把{obj}给了{d}。后者带着它去了{x}，前者留在{y}。',f'{c}将{obj}转交给{d}。接手的人带着它到了{x}，送出的人在{y}。',f'从{c}手里接过{obj}的是{d}。此人携它去往{x}，{c}仍在{y}。')
                q=[(f'{obj}去了哪里？',x),(f'谁收到了{obj}？',d),(f'{c}在哪里？',y)]
            else:
                claim=b if do else a
                story=phrase(f'甲和乙同样可靠。甲说{obj}此刻在{a}。乙说它此刻在{claim}。',f'两份同样可信的记录同时标注同一个{obj}。第一份写{a}，第二份写{claim}。',f'关于唯一的{obj}，同一时刻有两条等可信定位，分别是{a}与{claim}。')
                q=[(f'{obj}究竟在哪？',CONFLICT if do else a),('第一条信息给出哪里？',a),('第二条呢？',claim)]
            if n%2: story=noise+story
            else: story+=noise
            yield dict(pair=f'{split}-{n}',flip=flip,kind=kind,text=story,qa=q,depth=scene_depth)

def build():
    stats={}
    seen=set()
    for split,count,seed in [('train',6000,611),('tune',512,613),('challenge',2504,617)]:
        rows=list(cases(split,count,seed))
        for a,b in zip(rows[::2],rows[1::2]):
            assert a['text']!=b['text'] and a['qa'][0][1]!=b['qa'][0][1]
        group={x['text'] for x in rows}
        assert not seen & group
        seen.update(group)
        path=RUN/('scenes-'+split+'.jsonl')
        dump(path,rows)
        stats[split]=dict(pairs=count,stories=len(rows),unique=len(group),sha256=digest(path))
    write(RUN/'scenes.json',stats)
    print(stats)
if __name__=='__main__':
    build()
