"""Decode exported Phase II address snapshots; file name encodes address convention."""
from pathlib import Path
import argparse
from address import prepare,objective,extract,inputs
from decode import load
from shortcuts import RUN

def answer(path,text,question):
    mode,seed,offset,order=path.stem.split('-')
    assert offset in ['next','now','mean']
    c=prepare('char')
    if len(text)!=len(c.encode(text)) or len(text)+len(c.encode(question))>508:
        raise ValueError('the address probe requires single-token context characters and at most 512 input positions')
    batch=inputs(c,[(text,question)])
    i,j=objective(load(path),mode,batch,offset=offset)[0]
    return extract(text,i,j)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('weights',type=Path)
    p.add_argument('context')
    p.add_argument('question')
    a=p.parse_args()
    print(answer(a.weights,a.context,a.question))
