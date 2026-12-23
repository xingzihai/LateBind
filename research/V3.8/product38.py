"""Capture-safe prefix product VJP on dimension 1, including exact-zero gates."""
import torch

def suffix(z):return z.flip(1).cumsum(1).flip(1)

class Prefix(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x):
        y=x.cumprod(1)
        ctx.save_for_backward(x,y)
        return y
    @staticmethod
    def backward(ctx,dy):
        x,y=ctx.saved_tensors
        # Before the first zero, any later product containing a zero contributes zero.
        zeros=x==0
        safe=x.masked_fill(zeros,1.)
        ordinary=suffix(dy*y)/safe
        # Exactly the first zero can have a nonzero derivative. Replacing zeros by
        # one gives product excluding that zero, up to (not including) the next.
        single=zeros.cumsum(1,dtype=torch.int32)==1
        first=suffix((dy*safe.cumprod(1)).masked_fill(~single,0.))
        return torch.where(zeros & single,first,ordinary)

def product(x):return Prefix.apply(x)
