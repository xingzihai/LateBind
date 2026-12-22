"""Execute only small, allowlisted Python functions, in a separate resource-limited worker."""
import ast, math, json,sys,subprocess,resource,signal,os,collections
from pathlib import Path
BUILTINS={n:getattr(__import__('builtins'),n) for n in 'abs all any bool dict enumerate filter float int len list map max min pow range reversed round set sorted str sum tuple zip ord chr bin hex oct divmod isinstance type'.split()}
METHODS=set('append extend insert pop remove sort reverse split strip rstrip lstrip join startswith endswith lower upper count index find replace isdigit isalpha isalnum islower isupper isspace title capitalize swapcase get values keys items add update union intersection difference issubset issuperset copy setdefault'.split())
ALLOWED=set('Module FunctionDef arguments arg Return Expr Pass Assign AugAssign For While If Break Continue IfExp ListComp SetComp DictComp GeneratorExp comprehension Index Slice Subscript List Tuple Set Dict Constant Name Load Store Call keyword Attribute BinOp BoolOp UnaryOp Compare Eq NotEq Lt LtE Gt GtE In NotIn Is IsNot Or And Not UAdd USub Add Sub Mult Div FloorDiv Mod Pow BitAnd BitOr BitXor USub Assert'.split())
def check(node):
    ns=list(ast.walk(node))
    if len(ns)>550:raise ValueError('size')
    for n in ns:
        if type(n).__name__ not in ALLOWED:raise ValueError('restricted')
        if isinstance(n,ast.Name) and (n.id.startswith('_') and n.id!='_'):raise ValueError('name')
        if isinstance(n,ast.Attribute) and n.attr not in METHODS:raise ValueError('attribute')
        if isinstance(n,ast.Constant) and not isinstance(n.value,(int,str,bool,float,type(None))):raise ValueError('constant')
        if isinstance(n,ast.Call) and not (isinstance(n.func,ast.Name) and n.func.id in BUILTINS or isinstance(n.func,ast.Attribute) and n.func.attr in METHODS):raise ValueError('call')
def timed_out(*_):raise TimeoutError
def grade(code,tests):
    try:
        tree=ast.parse(code)
        compile(tree,'<candidate>','exec')
    except Exception:return ['syntax',0]
    try:
        if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef) or tree.body[0].name!='solve':raise ValueError()
        f=tree.body[0]
        if f.decorator_list or len([n for n in ast.walk(f) if isinstance(n,ast.FunctionDef)])!=1:raise ValueError()
        check(tree)
        prog=compile(tree,'<candidate>','exec')
    except Exception:return ['restricted',0]
    ok=0;reason='pass'
    for a,expected in tests:
        signal.setitimer(signal.ITIMER_REAL,.035)
        try:
            env={'__builtins__':BUILTINS.copy()}
            exec(prog,env)
            ans=env['solve'](*ast.literal_eval(a))
            val=ast.literal_eval(expected)
            if (ans==val and type(ans)==type(val)) or (isinstance(val,float) and isinstance(ans,(float,int)) and math.isclose(val,ans,abs_tol=1.e-7,rel_tol=1.e-7)):ok+=1
            elif reason=='pass':reason='wrong'
        except BaseException as e:
            reason=type(e).__name__
            if isinstance(e,(MemoryError,TimeoutError)): break
        finally:signal.setitimer(signal.ITIMER_REAL,0)
    return [reason,ok]
def run(rows):
    out=[]
    for i in range(0,len(rows),256):
        batch=rows[i:i+256]
        try:
            p=subprocess.run([sys.executable,'-I','-S',str(Path(__file__).resolve()),'--worker'],input=json.dumps(batch),text=True,capture_output=True,timeout=9,env={'LANG':'C.UTF-8'})
            if p.returncode:raise RuntimeError()
            out.extend(json.loads(p.stdout))
        except (RuntimeError,subprocess.TimeoutExpired,json.JSONDecodeError):
            if len(batch)==1:out.append(['worker_limit',0])
            else:
                m=len(batch)//2
                out+=run(batch[:m])+run(batch[m:])
    return out
if __name__=='__main__' and sys.argv[-1]=='--worker':
    for kind,lim in [(resource.RLIMIT_AS,160<<20),(resource.RLIMIT_CPU,6),(resource.RLIMIT_FSIZE,0),(resource.RLIMIT_NOFILE,10),(resource.RLIMIT_CORE,0)]:
        resource.setrlimit(kind,(lim,lim))
    signal.signal(signal.SIGALRM,timed_out)
    print(json.dumps([grade(*row) for row in json.load(sys.stdin)]))
