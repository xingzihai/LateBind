"""Real-size deterministic restore test in ephemeral subdirectories."""
import argparse,tempfile
from pathlib import Path
import torch
from torch_train import train,OUT,write,REPORT
def check():
    with tempfile.TemporaryDirectory(dir=OUT) as work:
        def run(sub,steps):
            args=argparse.Namespace(device='cpu',seed=11,mode='read',head='span',stop=steps,
                                    dest=Path(work)/sub,micro=4)
            train(args)
            return args.dest/'torch-read-span-11.pt'
        run('interrupted',1)
        a=torch.load(run('interrupted',2),weights_only=True)
        b=torch.load(run('continuous',2),weights_only=True)
        assert a['history']==b['history'] and a['config']==b['config']
        count=0
        for k in a['model']:
            assert torch.equal(a['model'][k],b['model'][k])
            count+=1
        for k,z in a['opt']['state'].items():
            for key,x in z.items():
                assert torch.equal(x,b['opt']['state'][k][key])
                count+=1
        record=dict(seed=11,torch=str(torch.__version__),device='cpu',identical_tensors=count,
                    compared_steps=2,interrupted_after=1,trace=a['history'])
        print(record)
        write(OUT/'torch-restore.json',record)
if __name__=='__main__': check()
