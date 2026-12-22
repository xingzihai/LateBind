"""Use a pointer probe with single-token characters. No references required."""
import argparse
from decode import load
from common import RUN
from segmentation import prepare
from pointer import inputs, objective, extract

def answer(mode,context,question,weights=None):
    c=prepare('char')
    if not context or not question: raise ValueError('empty passage or question')
    if len(c.encode(context))!=len(context):
        raise ValueError('this probe requires one token per context character')
    if len(context)+len(c.encode(question))+4>512:
        raise ValueError('input exceeds the 512-token limit')
    w=load(weights or RUN/f'pointer-{mode}.npz')
    if 'span' not in w: raise ValueError('need an extractive probe')
    batch=inputs(c,[(context,question)])
    i,j=objective(w,mode,batch)[0]
    return extract(context,i,j)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['read','attention'])
    p.add_argument('context')
    p.add_argument('question')
    p.add_argument('--weights')
    args=p.parse_args()
    print(answer(args.mode,args.context,args.question,args.weights))
