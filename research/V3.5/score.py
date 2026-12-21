from pathlib import Path as P
import json,sys
g,tag,name=sys.argv[1:]
root=P('received')/g
sys.path.insert(0,str(P('Bsrc' if g=='B' else 'LateBind-Coder-V3').resolve()))
import grade34 as score
c=score.codec(root/'data')
assert score.digest(root/'data/manifest.json')==json.load(open('protocol.json'))['hashes'][g]
assert score.digest(root/'data/vocab.json')==json.load(open(root/'data/manifest.json'))['hashes']['vocab.json']
assert (root/(tag+'-verified.json')).exists()
cmd=score.sandbox()
if name=='mid':
 root=root/('mid-'+tag)
 name='novel34'
 path=next(root.glob('snapshot-*-novel34.jsonl'))
 tag=path.stem.rsplit('-',1)[0]
 if g!='B':score.KINDS=('late','transformer','base','noloss')
else:assert g=='B' and json.load(open(root/tag/'settings.json'))['arms']==['late','S','R','R0']
tasks=score.suite(root,name)
score.references(cmd,tasks)
out=root/'scores';out.mkdir(exist_ok=True)
score.score(cmd,root,name,tag,tasks,c,out)
