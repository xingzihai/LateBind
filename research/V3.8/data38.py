"""Generate both treatments and seal held-out rows without printing prompts."""
import sys,random,re
from pathlib import Path as P
from itertools import product
sys.path.insert(0,str(P(__file__).resolve().parent.parent/'V3.7'))
from scope import SIG,tests,render
from fragment import *
from binding32 import pieces

TRAIN=['Check {t} and do not check {o}.','The test skips {o} and takes {t}.',
       'Compare {t} while ignoring {o}.','Ignore {o}, then check {t}.']
DEV=['Only {t} matters for testing, never {o}.','Leave {o} out and check {t}.']
NEW=['Of {o} and {t}, the latter is subject to comparison.',
     'It is {t} that the check concerns, to the exclusion of {o}.',
     'What should be tested? Not {o} but {t}.',
     'Let {t} serve as the operand of the test in place of {o}.']

def make(s,i,f,v,style,edit=''):
    op,k,cmp,n,d,total=s
    x,y=('x','y') if f%2 else ('y','x')
    t,o=(y,x) if v else (x,y)
    neg=(i//2)%2
    rel=(('greater than','at least'),('at most','below'))[neg][cmp=='>=']
    if f>=2:rel=(('>','>='),('<=','<'))[neg][cmp=='>=']
    extra=(' or divisible by ' if neg else ' and not divisible by ')+str(d) if d else ''
    check=style.format(t=t,o=o)
    define=f'For each element {x} of nums, compute {y} = {x} {op} {k}.'
    if edit in ('define','all'):define=f'From each {x} in nums obtain {y} by computing {x} {op} {k}.'
    verb='Drop' if neg else 'Save'
    cond=f'{verb} {y} if the selected value is {rel} {n}{extra}.'
    if edit in ('condition','all'):cond=f'When the chosen number is {rel} {n}{extra}, {verb.lower()} {y}.'
    end='Return '+('the sum' if total else 'a list')+' of saved values in input order.'
    if edit=='all':end='Give back '+('the sum of saved numbers.' if total else 'all saved numbers as a list in order.')
    words=[define,check,cond] if i%2 else [cond,check,define]
    task=' '.join(words+[end])
    # Recover the linked variable from the actual text, independent of direction.
    pat=style.replace('{o}','[xy]').replace('{t}','([xy])').replace('?','\\?')
    choice=re.search(pat,task)[1]
    var=re.search(r'(?:compute|obtain) ([xy])',task)[1]
    assert (var==choice)==v
    return task

def build():
    data=P('data')
    c=codec(data)
    assert len(c.v)+261==2444
    hist=analyze(data)
    for split,info in read(HERE/'splits.json').items():
        path=P('sets37')/(split+'.jsonl')
        assert sha(path)==info['sha256']
        for r in rows(path):
            hist['behavior'].add(fingerprint(tuple(r['rule']),r['version']))
            hist['ast'].add(norm(SIG+'\n'+r['body']))
            hist['text'].add(sha_value(r['task']))
            hist['prompt'].add(sha_value(c.prompt(r)))
    pool=list(product('+*',range(2,33),['>','>='],range(19,100),[0,2,3,5,7,11],[0,1]))
    rng=random.Random(3804)
    rng.shuffle(pool)
    used={};report={}
    out=P('sets')
    out.mkdir(exist_ok=True)
    for split,plan in [('train',[('train',2048)]),('dev',[('dev',64)]),
                       ('confirm',[('combo',64),('near',64)]+[('new'+str(j),32) for j in range(4)])]:
        rejects=Counter(); stats=Counter(); fresh=defaultdict(set); items=[];other=[];extra=[]
        for panel,count in plan:
            i=0
            for s in pool:
                op,k,cmp,n,d,total=s
                if (op=='*' and total and d!=0)!=(panel=='combo'):continue
                if used.get((k,n),split)!=split:continue
                fp=[fingerprint(s,v) for v in (0,1)]
                if fp[0]==fp[1]:
                    rejects['indistinguishable']+=1
                    continue
                if any(h in hist['behavior'] or h in fresh['behavior'] for h in fp):
                    rejects['behavior']+=1
                    continue
                tt=[tests(s,v) for v in (0,1)]
                if not any(l!=r for l,r in zip(*tt)):
                    rejects['no_witness']+=1
                    continue
                assert [x[0] for x in tt[0]]==[x[0] for x in tt[1]]
                for v in (0,1):assert spec(SIG+'\n'+render(s,v))[:2]==(s,v)
                mother=f'{panel}-{i:04}'
                for f,v in product(range(4),range(2)):
                    style=(NEW[int(panel[-1])] if panel.startswith('new') else
                           DEV[(i//4+f//2)%2] if split=='dev' else TRAIN[(i//4+f//2)%4])
                    task=make(s,i,f,v,style)
                    r=dict(id=f'{mother}-{f}-{v}',mother=mother,form=f,version=v,panel=panel,
                           task=task,sig=SIG,split=split,body=render(s,v),tests=tt[v],rule=s)
                    t,p=c.pair(r)
                    assert c.decode(t[1:t.index(2)],SIG)==task and c.decode(t[p:-1],SIG)==r['body']
                    assert len(t)<2048 and len(t)-p<=128 and t[p-1]==3 and t[-1]==4
                    for word in pieces(task):
                        stats['pieces']+=1
                        if word not in c.d and word.strip()!='nums':
                            stats['byte_fallback']+=1
                            stats['split']+=int(len(word.encode())>1)
                    stats['prompt_tokens']+=p
                    stats['input_tokens']+=len(t)-1
                    keys=dict(text=sha_value(task),prompt=sha_value(t[:p]),ast=norm(SIG+'\n'+r['body']),behavior=fp[v])
                    for key,val in keys.items():
                        assert val not in hist[key]
                        fresh[key].add(val)
                    names=re.findall(r'\b[xy]\b',task)
                    for j,name in enumerate(names):stats['position_y_correct_'+str(j)]+=int((name=='y')==v)
                    if v:
                        a0=c.prompt(items[-1])
                        assert sorted(a0)==sorted(t[:p]) and a0!=t[:p]
                        stats['same_bag_length']+=1
                    items.append(r)
                    if split=='train':
                        d0=dict(r,task=make(s,i,f,v,TRAIN[0]))
                        u,q=c.pair(d0)
                        assert q==p and u[q:]==t[p:]
                        other.append(d0)
                        stats['style_'+str(TRAIN.index(style))]+=1
                    if split=='dev':
                        for edit in ['define','condition','all']:
                            extra.append(dict(r,task=make(s,i,f,v,style,edit),panel=edit,id=edit+'-'+r['id']))
                used[k,n]=split
                i+=1
                if i==count:break
            assert i==count,(panel,i)
        for key,values in fresh.items():hist[key].update(values)
        assert len(fresh['prompt'])==len(items)
        for key,pack in [(split,items),('D0',other),('extra',extra)]:
            if not pack:continue
            dest=out/(key+'.jsonl')
            write(dest,pack)
            report[key]=dict(rows=len(pack),sha256=sha(dest))
            if key==split:report[key].update(stats=stats,rejects=rejects,unique={k:len(v) for k,v in fresh.items()})
    dump('splits38.json',report)
    print(report)
if __name__=='__main__':build()
