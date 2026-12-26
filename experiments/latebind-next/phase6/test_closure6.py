"""Small artificial regression fixtures. No corpus, model or real cache is accessed."""
import csv,io,unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import dev6,freeze6,stats6
from score6 import PAN,address,free,summarize

class Closure(unittest.TestCase):
    def test_cohort(self):
        units=[dev6.unit(*x) for x in dev6.grid()]
        r=[u+'-'+a for u in units for a in ('R0','R100','R25','R50','R75')]
        q=[u+'-'+a for u in units[:8] for a in ('Q1','Q2')]
        dev6.cohort(r+q,full=True)
        dev6.cohort([n for n in r if n.endswith(('-R0','-R100'))])
        for bad in [r,r+q[1:],r+[u+'-Q1' for u in units[:16]],r+q+[q[0]]]:
            with self.assertRaises(AssertionError):dev6.cohort(bad,full=True)
        self.assertIn(('Q2','R0'),stats6.CONTRASTS)

    def test_replay_inputs(self):
        # Use four synthetic one-batch stages and distinguish both routes.
        u=dev6.unit(*dev6.grid()[0])
        x=np.array([[1,2]],np.int32)
        h=[{} for _ in range(512)]
        for j in range(0,512,128):
            h[j]=dict(batch=dev6.hashbatch((x,x)),second=dev6.hashbatch([x]))
        with patch.object(dev6,'readj',return_value=h),patch.object(dev6,'make_batch',return_value=((x,),x,None)), \
             patch.object(dev6,'plan',return_value=[[0]]),patch('query6.second',return_value=x):
            dev6.check_inputs([u+'-Q1'])
            for key in ['batch','second']:
                with patch.dict(h[384],{key:'different'}):
                    with self.assertRaises(AssertionError):dev6.check_inputs([u+'-Q1'])

    def test_missing_panel_and_bad_fingerprint(self):
        with TemporaryDirectory() as d,patch.object(freeze6,'CACHE',Path(d)):
            path=Path(d)/'fake'/'confirm'
            path.mkdir(parents=True)
            for panel in PAN[:-1]:
                z=np.zeros((1024*dev6.size(panel),2,4),np.float32)
                np.savez(path/f'512-{panel}.npz',z=z,pred=free(z),fingerprint='sample')
            self.assertEqual(freeze6.cached('fake','sample'),PAN[-1:])
            with self.assertRaises(AssertionError):freeze6.cached('fake','wrong')

    def test_pairs_and_errors(self):
        rows=[]
        for m in range(2):
            for s in range(2):
                names=['甲','乙']
                places=['北京','广州'][::1-2*s]
                body=f'今天甲在{places[0]}，昨天甲在武汉。今天乙在{places[1]}，昨天乙在长沙。'
                for j in range(2):rows.append((body,names[j]+'在哪',places[j],0,m,s,j,names,places))
        z=np.zeros((8,2,len(body)+2),np.float32)
        for i,(body,_,gold,*_) in enumerate(rows):z[i,[0,1],address(body,gold)]=1
        _,a=summarize(rows,z,free(z),'reverse')
        for i in range(2):z[i,[0,1],address(rows[i][0],'武汉')]=2
        r,b=summarize(rows,z,free(z),'reverse')
        out=io.StringIO()
        totals=stats6.records(csv.writer(out),'unit-Q2','reverse',rows,b,free(z))
        self.assertEqual((r['lost'],r['lost_yesterday'],totals['own_yesterday'],totals['other_yesterday']),(1,2,1,1))
        self.assertEqual(len(out.getvalue().splitlines()),8)
        ex=[]
        stats6.cases('unit-Q1','unit-Q2',('reverse',rows),{'unit-Q1':a,'unit-Q2':b},ex)
        self.assertEqual([(r['swap'],r['person']) for r in ex],[(0,0),(0,1),(1,0),(1,1)])

if __name__=='__main__':unittest.main()
