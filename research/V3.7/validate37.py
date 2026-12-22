from common import *
import csv
def validate():
    seal=read('seal.json')
    assert sha('PROTOCOL.md')==seal['protocol']
    for k,v in seal['scripts'].items():assert sha(k)==v
    assets=read('assets_manifest.json')
    assert len(assets)==12
    for m,a in zip(assets,read('remote_assets.json'),strict=True):
        assert a['name']==m['name'] and a['digest']=='sha256:'+m['sha256']
        assert a['state']=='uploaded' and a['size']==m['bytes']
    total=answers=0
    for r in assets:
        j=r['job'];f=j.startswith('F1')
        d=P('supplement')/j.replace('F1','P1') if f else P('runs')/j
        opt,rep=read(d/'settings.json'),read(d/'summary.json')
        assert rep['sha256']==r['members']
        assert opt['pack']==read(OLD/'protocol.json')['hashes']['F' if f else 'M']
        assert opt['params']==7137920
        n=len(opt['arms'])
        assert opt['tokens']<=rep['seen']<opt['tokens']+4096
        total+=rep['seen']*n;answers+=rep['answers']*n
        steps=list(rows(next(d.glob('steps-*.jsonl'))))
        assert len(steps)==rep['steps'] and steps[-1]['seen']==rep['seen']
        assert all(x['step']==i for i,x in enumerate(steps,1))
        for arm in opt['arms']:
            path=P('supplement/scores' if f else 'scores')
            for label,count in [('dev',256),('novel34',128)]:
                assert len(list(rows(path/f'{j}-{arm}-{label}.jsonl')))==count
            if opt['tokens']==40000000:
                assert seal['weights'][j+'-'+arm]==rep['sha256'][arm+'.pt']
                assert len(list(rows(path/f'{j}-{arm}-confirm.jsonl')))==2048
    print('54 models',total,answers)
    perf=list(csv.DictReader(open('performance.csv')))
    assert len(perf)==208 and sum(int(r['n']) for r in perf if r['window']=='all')==188032
    assert all(len(list(rows(p)))==51 for p in P('perf').glob('*.jsonl'))
    print('verified seal, counts and all performance groups')
if __name__=='__main__':validate()
