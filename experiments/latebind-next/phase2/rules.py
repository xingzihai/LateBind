"""Explicit in-grammar ceiling, with no access to examples' labels or scene IDs."""
import re,collections
from shortcuts import *
from scenes import NAMES
from evaluate import nearest

def interpret(t,q):
    # Temporal role and bare follow-up questions.
    yesterday=re.search('昨天(..)在(..)|昨晚(..)还在(..)|往前推一天，他待在(..)',t)
    today=re.search('今天(..)在(..)|(..)今天到了(..)|目前(..)身处(..)',t)
    late=re.search('昨晚还在(..)',t)
    if yesterday or late:
        def last(match):
            return [x for x in match.groups() if x][-1] if match else UNKNOWN
        if '昨天' in q: return last(yesterday or late)
        if '今天' in q: return last(today)
        return UNKNOWN
    prev=re.search('(?:告示说|原通知误称)[^。，]+?在(..)|公告上的(..)写错了',t)
    if prev:
        cur=re.search('(?:更正为|更正后为|其实存放在)(..)',t)
        if q.startswith(('原先','更正前')): return prev[1] or prev[2]
        if q.startswith(('谁','是谁')) or cur is None: return UNKNOWN
        return cur[1]
    centre=re.search('(..)在..和..之间|从..到..，中途只经过(..)|..、(..)、..沿直线依次排列',t)
    if centre:
        return UNKNOWN if '东边' in q else next(x for x in centre.groups() if x)
    claims=re.search('此刻在(..)。乙说它此刻在(..)|第一份写(..)，第二份写(..)|分别是(..)与(..)',t)
    if claims:
        a,b=[x for x in claims.groups() if x]
        if q.startswith('第一'): return a
        if q.startswith('第二'): return b
        return a if a==b else CONFLICT
    if '纸条记下' in t:
        m=re.search('(..)在(..)，[^，。]*交给了|(..)在(..)拿到了|由身处(..)的(..)收下',t)
        a,b=[x for x in m.groups() if x]
        if m[5]: a,b=b,a
        if '纸条' in q: return b
        if '谁' in q: return a
        return re.search('带着它去了(..)',t)[1]
    if '如果今天' in t:
        if '现在' in q: return re.search('现在在(..)',t)[1]
        if '明天' in q and re.search('今天(下雨了|已经开始下雨|确实下起雨来)。',t):
            return re.search('一定会去(..)',t)[1]
        return UNKNOWN
    if '号箱' in t:
        edges={}
        for s in t.split('。'):
            if '运抵' in s:
                box,x,y=re.fullmatch('(.+)从(..)运抵(..)',s).groups()
                edges[box]=y
            elif '装着' in s:
                u,v=s.split('装着')
                edges[v]=u
            elif '放进' in s:
                u,v=s.split('放进')
                edges[u]=v
            elif '被收进' in s:
                u,v=s[:-1].split('被收进')
                edges[u]=v
        if '出发' in q: return x
        token=re.split('最后|直接',q)[0]
        if '直接' in q: return edges.get(token,UNKNOWN)
        visited=set()
        while token in edges:
            if token in visited: return UNKNOWN
            visited.add(token)
            token=edges[token]
        return token
    if '谁收到' in q:
        m=re.search('给了(..)|转交给(..)|的是(..)',t)
        return next(x for x in m.groups() if x)
    if '去了哪里' in q:
        return re.search('(?:带着它去了|带着它到了|携它去往)(..)',t)[1]
    m=re.search('前者留在(..)|送出的人在(..)|仍在(..)',t)
    return next(x for x in m.groups() if x) if m else UNKNOWN

# Lexical controls get the three public character alphabets and no story-specific IDs.
ent=re.compile('|'.join('['+s+']{2}' for s in NAMES)+r'|\d+号箱')
def last(t,q):
    z=ent.findall(t)
    return z[-1] if z else ''
def related(t,q):
    candidates=list(ent.finditer(t))
    anchors=[i for i in range(len(t)-1) if t[i:i+2] in q]
    if not anchors: return last(t,q)
    xs=[(min(abs(m.start()-i) for i in anchors),-m.start(),m[0]) for m in candidates if m[0] not in q]
    return min(xs)[2] if xs else last(t,q)

def run():
    from diagnose import measures
    from common import dump
    rows=list(read(OUT/'diagnostics.jsonl'))
    tables=fit(train())
    strategies={'last':last,'related':related,'match':nearest,'grammar':interpret}
    strategies.update({key:(lambda t,q,k=key:predict(tables,k,t,q)) for key in tables})
    for name,fn in strategies.items():
        out=[fn(t,q) for *_,t,q,y in rows]
        stats=measures(rows,out)
        print(name,[(r['split'],r['hits'],r['n']) for r in stats if r['variant']=='base'])
        if name=='grammar':
            bad=Counter((r[0],r[1],r[4]) for r,z in zip(rows,out) if z!=r[-1])
            print('grammar differences',bad.most_common(10))
        write(OUT/(name+'.scores'),dict(name=name,scope='full',stats=stats))
        dump(OUT/(name+'.answers'),out)
if __name__=='__main__': run()
