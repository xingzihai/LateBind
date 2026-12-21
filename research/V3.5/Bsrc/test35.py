"""Causality, step equivalence, state size and matched initialization."""
from pathlib import Path
import sys
import unittest
import torch
from plan34 import PlanModel, Model
from binding32 import codec
from infer import prefill
from speed import cache_bytes,select_active

DEVICE='cuda' if '--cuda' in sys.argv else 'cpu'


class Plan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(3)
        cls.c=codec(Path('runs/v34-100m/data'))
        torch.manual_seed(2702)
        cls.net=PlanModel(variant=variant,supervise=variant!="R0").to(DEVICE).eval()

    def test_anchors(self):
        from labels34 import labels,explain
        label=labels('def solve(x,y): return [k+4 for k in y if k>=12 and k%3!=0]')
        self.assertEqual(list(explain(label).values()),['list','Add','GtE','4','12','3','arg1','none'])
        self.assertEqual(list(explain(labels('def solve(a,b): return b-a')).values())[-2:],['arg1','arg0'])
        self.assertEqual(sum(p.numel() for p in self.net.parameters() if p.requires_grad),7137920)
        base=Model('late')
        base.load_state_dict(self.net.state_dict(),strict=True)
        self.assertEqual(sum(p.numel() for p in Model('transformer').parameters()),7137920)

    @torch.inference_mode()
    def test_step(self):
        nominal=[dict(task=f'Return the sum of numbers greater than {j}.',sig='def solve(nums):') for j in (2,3,4)]
        x=torch.tensor([self.c.prompt(r) for r in nominal],device=DEVICE)
        n=x.size(1)
        y=torch.randint(5,2444,(3,8),device=DEVICE)
        scores=self.net(torch.cat((x,y),1))
        perturbed=self.net(torch.cat((x,y.flip(1)),1))
        torch.testing.assert_close(scores[:,:n],perturbed[:,:n],atol=1e-5,rtol=0)
        logits,state=prefill(self.net,x)
        self.assertEqual(tuple(state['m'].shape),(3,5,9 if variant=="S" else 17,64))
        stream=dict(prompt=n)
        for i in range(n):
            step=self.net.stream(x[:,i],stream)
        torch.testing.assert_close(logits,step,atol=2e-4,rtol=0)
        torch.testing.assert_close(logits,scores[:,n-1],atol=2e-4,rtol=0)
        select_active(state,[2,0])
        for i in range(y.size(1)):
            part=self.net.stream(y[[2,0],i],state)
            torch.testing.assert_close(part,scores[[2,0],n+i],atol=2e-4,rtol=0)
        for i in [2,0]:
            solo,_=prefill(self.net,x[i:i+1])
            torch.testing.assert_close(solo[0],logits[i],rtol=0,atol=2e-4)
        self.assertGreater((logits-self.net(x,disable=True)[:,-1]).abs().max().item(),1e-4)

    def test_auxiliary_gradient(self):
        from labels34 import VOCABS
        m=PlanModel(variant=variant,supervise=variant!="R0").to(DEVICE)
        x=torch.tensor([[1,51,58,2,260,3,55,4]],device=DEVICE)
        m(x)
        plan=m.plan_logits
        self.assertEqual(list(plan.shape),[1,8,112])
        for i,v in enumerate(VOCABS):
            self.assertLess(plan[0,i].argmax().item(),len(v))
        torch.nn.functional.cross_entropy(plan[0],torch.zeros(8,dtype=torch.long,device=DEVICE)).backward()
        self.assertGreater(m.query.weight.grad.norm().item(),0.)
        m(x[:,:6])
        torch.testing.assert_close(m.plan_logits,plan,rtol=0,atol=5e-5)

    def test_prefix_only(self):
        h=torch.randn(2,30,320,device=DEVICE,requires_grad=True)
        sep=torch.tensor([8,11],device=DEVICE)
        go=sep+7
        slots=self.net.slots(h,sep,go)
        grad,=torch.autograd.grad(slots.float().square().sum(),h)
        for i in [0,1]:
            self.assertTrue(grad[i,:sep[i]].abs().sum()>0)
            self.assertTrue(torch.all(grad[i,go[i]+1:]==0))

    @torch.inference_mode()
    def test_long(self):
        x=torch.randint(5,2444,(1,2048),device=DEVICE)
        x[0,0]=1
        x[0,-9]=2
        x[0,-2]=3
        out=self.net(x)
        v,cache=prefill(self.net,x[:,:-1])
        torch.testing.assert_close(out[:,-2],v,atol=2e-4,rtol=0)
        torch.testing.assert_close(out[:,-1],self.net.stream(x[:,-1],cache),atol=2e-4,rtol=0)
        self.assertEqual(cache_bytes(cache),(335 if variant=="S" else 345)*1024)


if __name__=='__main__':
    import os
    variant=os.environ["ARM"]
    unittest.main(argv=[a for a in sys.argv if a!='--cuda'])
