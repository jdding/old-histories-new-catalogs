import unittest
import numpy as np
from evaluate import compute, rank, metrics


class EvaluationTests(unittest.TestCase):
    def test_ties(self):
        for target in range(12):
            self.assertEqual(rank(np.ones(12),target),target+1)

    def test_scalar_reference(self):
        rng=np.random.default_rng(20260923)
        h=rng.normal(size=(5,7)).astype(np.float32);h/=np.linalg.norm(h,axis=1,keepdims=True)
        c=rng.normal(size=(19,7)).astype(np.float32);c/=np.linalg.norm(c,axis=1,keepdims=True)
        counts=np.arange(1,20);target=6
        dom,ranks,_=compute(h,c,counts,target,[.125,.25,.5])
        anchors=np.array([[sum(float(x)*float(y) for x,y in zip(v,z)) for z in c] for v in h])
        center=h.astype(float).mean(axis=0);center/=np.linalg.norm(center)
        p=np.log1p(counts)/np.log1p(counts.max())
        for j,s in enumerate([.125,.25,.5]):
            d=1-s*np.sqrt(-2*np.log(np.exp(-(1-anchors)**2/(2*s*s)).mean(axis=0)))
            keys=np.rint(np.stack([c@center,d,p],axis=1)*1e6).astype(int)
            expected=sum(all(z>=keys[target]) and any(z>keys[target]) for z in keys)
            self.assertEqual(dom[j],expected)
        for i,sem in enumerate([anchors.max(axis=0),np.sort(anchors,axis=0)[-3:].mean(axis=0)]):
            self.assertEqual(ranks[i],rank(.5*sem+.5*counts/counts.max(),target))

    def test_single_anchor(self):
        h=np.array([[1,0]],np.float32);cat=np.array([[1,0],[0,1],[-1,0]],np.float32)
        d,r,coord=compute(h,cat,np.array([3,2,1]),1,[.125,.25,.5])
        self.assertTrue(np.array_equal(r,[2,2]));self.assertTrue(np.array_equal(d,[1,1,1]))
        np.testing.assert_allclose(coord[:,0],coord[:,1],atol=1e-6)

    def test_metrics_denominators(self):
        m=metrics(np.array([10,10,0,0]),np.array([1,20,1,20]))
        self.assertEqual(m['hit_capture'],.5);self.assertEqual(m['reachable_miss'],.5)
        self.assertEqual(m['blocked_hit10'],.5)

    def test_strict_monotone_and_weak_tie(self):
        target=np.array([0,1,1]);dom=np.tile([1,1,1],(10,1));a=np.vstack([target,dom])
        self.assertEqual(rank(np.exp(a).sum(axis=1),0),11)
        self.assertEqual(rank(np.exp(a).prod(axis=1),0),11)
        self.assertEqual(rank(a.max(axis=1),0),1)


if __name__=='__main__':unittest.main()
