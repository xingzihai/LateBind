from analyze37 import *
r=list(csv.DictReader(open('intervention.csv')))
out=[]
for k in ['S','base','LD','LV','LN']:
    for a in dict.fromkeys(x['action'] for x in r):
        g=[x for x in r if x['arm']==k and x['action']==a]
        assert len(g)==768
        rescue=sum(x['top']==x['right']!=x['native_top'] for x in g)
        broken=sum(x['native_top']==x['right']!=x['top'] for x in g)
        out.append(dict(arm=k,action=a,n=len(g),margin=st.mean(float(x['margin']) for x in g),
                correct=sum(x['top']==x['right'] for x in g),changed=sum(x['top']!=x['native_top'] for x in g),
                rescued=rescue,broken=broken))
table('controls.csv',out)
r=list(csv.DictReader(open('decline.csv')))
out=[]
for at in ('40','100'):
    for split in ['neg34','math34','implicit34','ask34']:
        for kind in ['number','boundary','mod']:
            g=[x for x in r if x['at']==at and x['split']==split and x['kind']==kind]
            out.append(dict(at=at,split=split,kind=kind,n=len(g),ok=sum(int(x['ok']) for x in g),
                margin=st.mean(float(x['margin']) for x in g),positive=sum(float(x['margin'])>0 for x in g),
                actual_first_foil=sum(int(x['free_at_foil']) for x in g),
                earlier=sum(0<=int(x['free'])<int(x['pos']) for x in g)))
table('degradation.csv',out)
