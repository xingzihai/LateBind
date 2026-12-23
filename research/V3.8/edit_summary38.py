from analyze38 import *
def summarize(folder):
    orig=rows(folder/'narrow-original.jsonl')
    for f in sorted(folder.glob('*.jsonl')):
        seq=rows(f)
        assert [r['id'] for r in seq]==[r['id'] for r in orig]
        yield dict(edit=f.stem[7:],**counts(seq,1),
            identical=sum(r['code']==orig[i]['code'] for i,r in enumerate(seq)),
            opposite=sum(r['code']==orig[i^1]['code'] for i,r in enumerate(seq)))
if __name__=='__main__':table(P('edits.csv'),list(summarize(P('evidence/edits'))))
