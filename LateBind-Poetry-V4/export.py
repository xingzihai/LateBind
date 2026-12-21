"""Bundle a V3 and a V4 network as an offline paired generator."""
import base64
from generate import *
torch.set_num_threads(1)
desc={};buf=bytearray()
for version,net in [('V3',load3()),('V4',load4())]:
    desc[version]={}
    for name,p in net.state_dict().items():
        if name in ['key.weight','query.weight']:continue
        x=p.numpy()
        scale=np.maximum(np.max(np.abs(x),axis=-1,keepdims=True),1.e-8)/127
        desc[version][name]=[len(buf),x.size,scale.reshape(-1).tolist()]
        buf.extend(np.rint(x/scale).clip(-127,127).astype('int8').tobytes())
meta={}
for name in names[:12]:
    meta[name]=[genre(name),FORMS[name][0],[[i,j,n,p,*rule(name,i),stage,*c[:3],tone_hint(name,i,j) if n else ''] for (i,j,n,p,r,stage),c in zip(layout(name),seq(name))]]
src=Path('page.html.in').read_text()
for key,value in [('FIELDS',FIELDS),('PARAMS',desc),('VOCAB',VOC),('BOOK',BOOK),('META',meta),('PLANS',PLANS),('THEMES',THEMES),('MOODS',MOODS),('PAIRS',PAIRS)]:
    src=src.replace('@@'+key+'@@',json.dumps(value,ensure_ascii=False,separators=(',',':')))
src=src.replace('@@B64@@',base64.b64encode(buf).decode()).replace('@@LICENSE@@',Path('LICENSE-data.txt').read_text())
Path('../LateBind-Poetry-V4.html').write_text(src)
