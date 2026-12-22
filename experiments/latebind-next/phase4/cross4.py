"""Planned contrasts on the stored factorial panel. No calls to neural inference."""
from analyze4 import *
from functools import lru_cache
def report(split):
    cfg=json.loads((REP/'branch.json').read_text())
    arms={'D':CORE[:6:2],'H':CORE[1:6:2]}
    if cfg['coverage']:arms.update(X=COVER[::2],Y=COVER[1::2])
    if cfg['head']=='gate':arms['gate']=cfg['models']
    @lru_cache(None)
    def per(arm,p):
        x=[events(fetch(n,split,p)) for n in arms[arm]]
        out=[]
        for k in ['em','both','dual','competition','four','pos_special','pos_length','pos_offset']:
            out.append(np.stack([t[k].reshape(32,-1).mean(-1) for t in x]))
        return np.stack(out,-1)
    def g(v,t=0,o=0,gap=2,f='plain'):return f'v-{v}-{t}-{o}-{gap}-{f}'
    absolute=[];contrasts=[]
    def contrast(effect,la,lp,ra,rp,extra=None):
        x=per(la,lp)-per(ra,rp)
        if extra is not None:x=x-(per(la,extra)-per(ra,extra))
        mean,l,h=ci(x.mean(0))
        row=dict(effect=effect,left=la,left_panel=lp,right=ra,right_panel=rp,adjust=extra or '')
        for j,k in enumerate(('em','both','dual','competition','four')):
            row[k]=mean[j];row[k+'_lo']=l[j];row[k+'_hi']=h[j]
        contrasts.append(row)
    for a in arms:
        for p in GRID:
            v=per(a,p).mean((0,1))
            absolute.append(dict(arm=a,panel=p,**dict(zip(['em','both','dual','competition','four','pos_special','pos_length','pos_offset'],v))))
        for v in VERBS:
            for t in (0,1):
                for o in (0,1):
                    contrast('noise_front_minus_back',a,g(v,t,o,0),a,g(v,t,o,2))
            contrast('day_word',a,g(v,1),a,g(v))
            contrast('subject_first',a,g(v,0,1),a,g(v))
            if v in ['去','去了','前往']:contrast('arrival_question',a,g(v,f='ask'),a,g(v))
        for x,y in [('在','居'),('去','赴'),('住在','在'),('去了','去'),('去了','前往'),('住在','去了')]:
            contrast('plain',a,g(x),a,g(y))
            if len(x)!=len(y):contrast('aligned',a,g(x,f='aligned'),a,g(y,f='aligned'))
    for left,right in ([('Y','X')] if cfg['coverage'] else [])+([('gate',cfg['arm'])] if 'gate' in arms else []):
        for v in VERBS:
            contrast('intervention',left,g(v),right,g(v))
            if v!='在':contrast('interaction_vs_location',left,g(v),right,g(v),g('在'))
    table(split+'-factorial.csv',absolute)
    table(split+'-contrasts.csv',contrasts)
if __name__=='__main__':report(sys.argv[1])
