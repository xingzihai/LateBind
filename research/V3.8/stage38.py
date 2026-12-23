"""GPU stages. Run after training and verify the gate before any generation."""
from eval38 import *
from probe38 import probe
from bench38 import bench
from gate38 import hardware
import fcntl

def finish():
    guard=P('run.lock').open('a')
    fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    gate=read('gate38.json')
    assert gate['protocol']==sha(V/'PROTOCOL.md')
    for name,h in gate['files'].items():assert sha(V/name)==h
    torch.backends.cuda.matmul.allow_tf32=False
    hardware()
    action=sys.argv[1]
    assert action in ('decision','diagnose','bench')
    for job in gate['jobs']:
        name=jobname(job)
        k,seed,data,budget=job
        folder=P('jobs')/name
        if P('STOP').exists():raise RuntimeError('STOP')
        if action=='decision':
            if data!='D1' or budget!=8000000 or k not in ('CR','C2','C0','T','L'):continue
            predict(folder,'cuda',['narrow','dev'],P('outputs')/name)
        elif action=='diagnose':
            predict(folder,'cuda',['narrow','dev','extra','old','novel34'],P('outputs')/name)
            if k.startswith('C'):
                target=P('probes')/name
                if not target.exists():
                    tmp=target.with_suffix('.part')
                    probe(folder,'cuda',tmp,['dev'])
                    assert read_bytes(tmp/'dev-normal.jsonl')==read_bytes(P('outputs')/name/'dev-normal.jsonl')
                    tmp.rename(target)
        else:
            if seed!=3811 or data!='D1':continue
            dest=P(f'perf{budget}')
            dest.mkdir(exist_ok=True)
            path=dest/f'bench-{k}.json'
            if not path.exists():bench(folder,'cuda',path)
        print(action,name,hardware(False),flush=True)

def read_bytes(p):return p.read_bytes()
if __name__=='__main__':finish()
