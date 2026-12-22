"""Strict, non-executing recognizer for the declared fragment. No inference on rejected rows."""
import ast as a
from collections import Counter,defaultdict
from functools import lru_cache
from common import *
from binding32 import codec
from labels34 import labels,FIELDS

def name(x):
    assert isinstance(x,a.Name)
    return x.id
def num(n):
    assert isinstance(n,a.Constant) and type(n.value)==int
    return n.value
def spec(code):
    tree=a.parse(code)
    f,=tree.body
    assert isinstance(f,a.FunctionDef) and not f.decorator_list
    arg,=f.args.args
    assert not (f.args.kwonlyargs or f.args.vararg or f.args.kwarg or f.args.posonlyargs or f.args.defaults)
    body=f.body
    assert isinstance(body[-1],a.Return)
    r=body[-1].value
    summed=isinstance(r,a.Call)
    if summed:
        assert name(r.func)=='sum' and not r.keywords and arg.arg!='sum'
        r,=r.args
    local=None
    if len(body)==1:
        assert isinstance(r,a.ListComp) or (summed and isinstance(r,a.GeneratorExp))
        g,=r.generators
        assert not g.is_async
        pred,=g.ifs
        emit=r.elt
        typ='comprehension'
    else:
        init,g,_=body
        assert isinstance(init,a.Assign) and isinstance(g,a.For) and not g.orelse
        dest,=init.targets
        dest=name(dest)
        assert dest!=arg.arg and (not summed or dest!='sum') and name(r)==dest
        *pre,cond=g.body
        assert isinstance(cond,a.If) and not cond.orelse
        pred=cond.test
        action,=cond.body
        if isinstance(action,a.AugAssign):
            assert not summed and num(init.value)==0 and isinstance(action.op,a.Add) and name(action.target)==dest
            emit=action.value
            summed=True
        else:
            assert isinstance(init.value,a.List) and not init.value.elts and isinstance(action,a.Expr)
            call=action.value
            assert isinstance(call,a.Call) and isinstance(call.func,a.Attribute) and call.func.attr=='append'
            assert name(call.func.value)==dest and not call.keywords
            emit,=call.args
        typ='loop'
        if pre:
            assign,=pre
            assert isinstance(assign,a.Assign)
            target,=assign.targets
            local=name(target)
            assert name(emit)==local and local not in (dest,arg.arg,name(g.target),'sum')
            emit=assign.value
    x=name(g.target)
    assert name(g.iter)==arg.arg and x not in (arg.arg,'sum') and (typ!='loop' or x!=dest)
    assert isinstance(emit,a.BinOp) and name(emit.left)==x
    op={a.Add:'+',a.Mult:'*'}[type(emit.op)]
    k=num(emit.right)
    assert (1 if op=='*' else 0)<k<=100
    def version(z):
        if isinstance(z,a.Name):
            assert z.id in (x,local)
            return int(z.id==local)
        assert a.dump(z)==a.dump(emit)
        return 1
    if isinstance(pred,a.BoolOp):
        assert isinstance(pred.op,a.And)
        test,mod=pred.values
    else:test,mod=pred,None
    assert isinstance(test,a.Compare)
    cmp,=test.ops
    c={a.Gt:'>',a.GtE:'>='}[type(cmp)]
    rhs,=test.comparators
    n=num(rhs)
    assert 0<=n<=200
    v=version(test.left)
    d=0
    if mod:
        assert isinstance(mod,a.Compare) and len(mod.ops)==1 and isinstance(mod.ops[0],a.NotEq)
        assert num(mod.comparators[0])==0 and isinstance(mod.left,a.BinOp) and isinstance(mod.left.op,a.Mod)
        d=num(mod.left.right)
        assert 2<=d<=20 and version(mod.left.left)==v
    return (op,k,c,n,d,int(summed)),v,typ+('_local' if local else '_inline')

@lru_cache(None)
def fingerprint(s,v):
    op,k,c,n,d,total=s
    out=[]
    for x in range(-32,241):
        y=x+k if op=='+' else x*k
        z=y if v else x
        out.append(y if (z>=n if c=='>=' else z>n) and (not d or z%d) else (0 if total else None))
    return sha_value((total,out))
def sha_value(o):return hashlib.sha256(json.dumps(o).encode()).hexdigest()

@lru_cache(None)
def parse(code):
    try:
        s,v,kind=spec(code)
        assert fingerprint(s,0)!=fingerprint(s,1)
        return s,v,kind,labels(code)
    except (SyntaxError,KeyError,AssertionError,ValueError,AttributeError,TypeError):
        return None

def analyze(data):
    c=codec(data)
    reasons=Counter();by=defaultdict(Counter);occ=Counter()
    groups=defaultdict(lambda:defaultdict(lambda:[Counter(),Counter()]))
    hist={k:set() for k in ['prompt','text','ast','behavior']}
    diff=seen=0
    sig='def solve(nums):'
    for src,p,t,l in corpus(data):
        seen+=1
        occ.update(i for i in t if i>=2323)
        prefix=t[:p]
        hist['prompt'].add(sha_value(prefix))
        hist['text'].add(sha_value(c.decode(prefix[1:prefix.index(2)],sig)))
        if prefix[prefix.index(2):].count(250)!=1 or any(252<=i<260 for i in t):
            reasons['not_simple_one_argument']+=1
            continue
        code=sig+'\n'+c.decode(t[p:-1],sig)
        hist["ast"].add(norm(code))
        item=parse(code)
        if not item:
            reasons['outside_fragment_or_ambiguous']+=1
            continue
        s,v,kind,plan=item
        diff+=tuple(l)!=plan
        hist['behavior'].add(fingerprint(s,v))
        by[src][kind+str(v)]+=1
        for key in ['all',kind,'loop' if kind.startswith('loop') else 'comprehension','local' if 'local' in kind else 'inline']:
            groups[key][s][v][tuple(l)]+=1
    def report(g):
        matched=collisions=pairs=identical=0
        for a0,a1 in g.values():
            if a0 and a1:
                matched+=1
                collisions+=bool(a0.keys()&a1.keys())
                pairs+=a0.total()*a1.total()
                identical+=sum(n*a1[k] for k,n in a0.items())
        return dict(semantic_keys=len(g),directions=[sum(v[i].total() for v in g.values()) for i in range(2)],
                    paired_keys=matched,keys_with_collision=collisions,row_pairs=pairs,colliding=identical,
                    rate=identical/pairs if pairs else '无可估计分母')
    out=dict(pack=sha(data/'manifest.json'),rows=seen,analyzed=seen-reasons.total(),excluded=reasons,
             by_source=by,reextracted_disagree=diff,counts={k:report(groups[k]) for k in
             ['all','loop','comprehension','local','inline','loop_local','loop_inline','comprehension_inline']},
             embedding_token_counts={str(i):occ[i] for i in range(2323,2444)})
    assert seen==199442 and diff==0
    dump('audit.json',out)
    print(out['counts'])
    return hist

@lru_cache(None)
def norm(code):
    try:
        t=a.parse(code)
        ids={}
        for z in a.walk(t):
            if isinstance(z,a.Name) and z.id not in ('sum','len','list'):
                z.id=ids.setdefault(z.id,'v'+str(len(ids)))
        return sha_value(a.dump(t))
    except SyntaxError:return None
