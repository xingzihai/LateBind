"""Independently replay evidence joins, numerical tables, gate and batch pairing."""
from bundle38 import *
from tempfile import TemporaryDirectory
from contextlib import chdir
from extend38 import decision

V=P(__file__).resolve().parent

def digest(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def verify(src,work):
    gate=read(src/'gate38.json')
    seal=read(src/'seal38.json')
    assert seal['gate']==digest(src/'gate38.json')
    assert gate['protocol']==seal['protocol']==digest(V/'PROTOCOL.md')
    for key,h in gate['files'].items():assert digest(V/key)==h
    assert seal['files']=={k:v for k,v in gate['files'].items() if k.endswith('.py')}
    assert seal['splits']==digest(V/'splits38.json')
    assert gate['jobs']==seal['groups'] and len(gate['jobs'])==42
    assert gate['jobs'][:27]==read(src/'gate8.json')['jobs']
    assert read(src/'replay-cuda.json')['identical'] and read(src/'graph-test/replay-cuda.json')['identical']
    for k in ('CR','C2','C0','CJ','T','L','G'):
        log=read(src/'graph-test'/f'parity-{k}.json')
        assert len(log)==16 and all(r[s]==0 for r in log for s in ('loss_err','grad_err','norm_err','param_err'))
    with chdir(work):
        assert decision()==gate['extended']==read(src/'decision.json')
    ids={}
    paired={}
    streams={}
    sizes={'confirm':2048,'dev':512,'extra':1536,'old':2048,'narrow':64,'novel34':128}
    for k,s,d,b in gate['jobs']:
        job=f'{b}-{d}-{s}-{k}'
        meta=read(work/'jobs'/job/'summary.json')
        assert meta['hashes']['end.pt']==seal['weights'][job] and meta['seen']>=b
        assert meta['cfg']==read(work/'jobs'/job/'config.json')
        assert meta['cfg']['precision']=='fp32' and meta['cfg']['graph']
        assert meta['cfg']['manifest']==seal['data']['manifest.json']
        def fingerprint(parts):return hashlib.sha256(json.dumps(parts,separators=(',',':')).encode()).hexdigest()
        series=[]
        reduced=[]
        for p in sorted((work/'jobs'/job).glob('log-*.jsonl')):
            for r in rows(p):
                assert r['step']==len(series)+1
                assert math.isfinite(r['ce']) and math.isfinite(r['grad'])
                f=[r[a] for a in ('seen','answers','new','padded','ids','source','batch')]
                series.append(f)
                reduced.append(f[:-1] if r['source']=='scope' else f)
        assert series[-2][0]<b<=series[-1][0] and len(series)==meta['steps']
        assert streams.setdefault((b,s,d),fingerprint(series))==fingerprint(series)
        assert paired.setdefault((b,s),fingerprint(reduced))==fingerprint(reduced)
        for label,size in sizes.items():
            data=rows(work/'outputs'/job/'scored'/f'{label}-normal.jsonl')
            order=[r['id'] for r in data]
            assert len(order)==size and order==ids.setdefault(label,order)
            assert all(r['ok']==(r['reason']=='pass' and r['passed']==r['cases']) for r in data)
    assert len(list((work/'probes').iterdir()))==21
    for detail in src.glob('restored-*.json'):
        item=read(detail)
        assert item['matching_generations']==item['total']==64 and item['optimizer_verified']
        assert item['sha256']['end.pt']==seal['weights'][item['job']]
    assert len(list(src.glob('restored-*.json')))==2
    orders={}
    for b,n in ((8000000,7),(40000000,5)):
        folder=work/f'perf{b}'
        assert len(list(folder.glob('bench-*.json')))==n
        for row in csv.DictReader((folder/'traffic.csv').open()):
            k,size=row['arm'],row['size']
            p=folder/f'bench-{k}.json'
            obj=read(p)
            assert obj['model']==seal['weights'][f'{b}-D1-3811-{k}']
            mix=obj['mixed'][size]
            assert mix['order']==orders.setdefault(size,mix['order'])
            answers=rows(folder/f'bench-{k}-{size}.jsonl')
            assert all(all(a[key]==val for key,val in x.items()) for a,x in zip(answers,mix['answers'],strict=True))
            answers.sort(key=lambda x:x['finish'])
            dur=mix['seconds']
            if row['window']=='middle':
                i,j=len(answers)//4,3*len(answers)//4
                dur=answers[j-1]['finish']-answers[i-1]['finish']
                answers=answers[i:j]
            assert sum(x['ok'] for x in answers)==int(row['passed'])
            assert float(row['correct_per_second'])==int(row['passed'])/dur

def main(src):
    with TemporaryDirectory() as tmp:
        work=P(tmp)
        expand(src,work)
        verify(src,work)
        out=work/'recomputed'
        out.mkdir()
        tables(work,out)
        pilots(work/'gpu-pilot',out/'pilotstats.csv')
        for f in out.iterdir():
            if f.suffix=='.gz':assert gzip.decompress(f.read_bytes())==gzip.decompress((src/f.name).read_bytes())
            else:assert f.read_bytes()==(src/f.name).read_bytes(),f.name
        print('42 endpoints, 21 probes, 12 benchmarks, pairing, gate, decision and tables OK')

if __name__=='__main__':main(V/'gpu')
