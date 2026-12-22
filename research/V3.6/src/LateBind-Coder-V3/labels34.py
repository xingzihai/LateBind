"""Eight static, independently checkable structural labels. No execution or type inference."""
import ast
from functools import lru_cache

FIELDS=('return','operation','comparison','number1','number2','number3','argument1','argument2')
FORMS=('other','list','sum','tuple','compare','str','dict','set','len','min','max','sorted',
       'bool','int','float','any','all','index','arithmetic','variable','join','abs','reversed')
OPS=('none','Add','Sub','Mult','Div','FloorDiv','Mod','Pow','BitOr','BitAnd','BitXor','LShift','RShift','other')
TESTS=('none','Gt','GtE','Lt','LtE','Eq','NotEq','In','NotIn','Is','IsNot')
NUMS=('none',)+tuple(str(i) for i in range(101))+('other',)
ARGS=('none','arg0','arg1','arg2','arg3','arg4')
VOCABS=(FORMS,OPS,TESTS,NUMS,NUMS,NUMS,ARGS,ARGS)
N=len(FIELDS)


def form(node):
    if isinstance(node,ast.Call):
        if isinstance(node.func,ast.Name) and node.func.id in FORMS:
            return node.func.id
        if isinstance(node.func,ast.Attribute) and node.func.attr=='join':
            return 'join'
    if isinstance(node,ast.Constant):
        return type(node.value).__name__ if type(node.value).__name__ in FORMS else 'other'
    return {ast.ListComp:'list',ast.List:'list',ast.SetComp:'set',ast.Set:'set',
            ast.DictComp:'dict',ast.Dict:'dict',ast.Tuple:'tuple',ast.Compare:'compare',
            ast.BinOp:'arithmetic',ast.Subscript:'index',ast.Name:'variable'}.get(type(node),'other')


@lru_cache(maxsize=80000)
def labels(code):
    f=ast.parse(code).body[0]
    args=[v.arg for v in f.args.args]
    nodes=sorted((v for v in ast.walk(f) if hasattr(v,'lineno')),key=lambda v:(v.lineno,v.col_offset))
    ret=next((v.value for v in nodes if isinstance(v,ast.Return)),None)
    op=next((type(v.op).__name__ for v in nodes if isinstance(v,(ast.BinOp,ast.AugAssign))),'none')
    cmp=next((type(v.ops[0]).__name__ for v in nodes if isinstance(v,ast.Compare)),'none')
    nums=[str(v.value) if 0<=v.value<=100 else 'other' for v in nodes if isinstance(v,ast.Constant) and type(v.value)==int]
    roles=list(dict.fromkeys('arg'+str(args.index(v.id)) for v in nodes
                    if isinstance(v,ast.Name) and isinstance(v.ctx,ast.Load) and v.id in args))
    tags=[form(ret),op if op in OPS else 'other',cmp,*(nums+['none']*3)[:3],*(roles+['none']*2)[:2]]
    return tuple(v.index(tag) for v,tag in zip(VOCABS,tags,strict=True))


def explain(ids):
    return {k:book[i] for k,book,i in zip(FIELDS,VOCABS,ids,strict=True)}

