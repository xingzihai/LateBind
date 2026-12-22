"""Arrays have [cluster,mirror,swap,person]. Statistics keep the cluster axis."""
import numpy as np
def events(actual,gold):
    assert actual.shape==gold.shape and actual.shape[1:]==(2,2,2)
    return outcomes(actual,actual==gold)

def outcomes(actual,ok):
    return dict(em=ok,both=ok.all(3),person=ok.all(2),changed=actual[:,:,:,0]!=actual[:,:,:,1],
                four=ok.all((2,3)))
def checks():
    g=np.array([[[[2,7],[7,2]],[[2,7],[7,2]]]])
    assert all(v.all() for v in events(g,g).values())
    for pred in [g*0+2,np.array([[[[2,2],[7,7]],[[7,7],[2,2]]]])]:
        v=events(pred,g)
        assert v['em'].mean()==.5 and not any(v[k].any() for k in ['four','both','changed'])
        assert v['person'].mean()==(0 if (pred==2).all() else .5)
    wrong=events(g[:,:,:,::-1],g)
    assert wrong['changed'].all() and not wrong['em'].any()
