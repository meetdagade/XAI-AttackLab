"""Run from root with python -B scripts/b1_tests.py."""
import unittest
from b1_explain import compare,mass,aggregate,top,ig
from b1_train import metrics,torch
from b1_rules import validate,fixture,schema,root,pd,np,json,bounds,tcp
from b1_split import allocate,fit,encode,row_ids

class Build(unittest.TestCase):
    def test_example(self):
        a=[4,-2,1,1,1,1]
        b=[4,-2,1,1,0,2]
        z=[0]*6
        np.testing.assert_allclose(mass(a),[.4,.2,.1,.1,.1,.1,0])
        self.assertEqual(top(a),[0,1,2,3,4])
        self.assertEqual(top(b),[0,1,5,2,3])
        c=compare(a,b)
        self.assertAlmostEqual(c["D"],.1)
        self.assertEqual((c["first"],c["change"],c["jaccard"]),(0,1,4/6))
        self.assertEqual((compare(a,z)["D"],compare(a,z)["change"]),(1,1))
        self.assertEqual((compare(z,z)["D"],compare(z,z)["change"],compare(z,z)["jaccard"]),(0,0,1))
        np.testing.assert_equal(aggregate([1,-1,2],["a","a","b"],["a","b"]),[0,2])

    def test_validation(self):
        x=pd.DataFrame(0,index=[0],columns=schema)
        x["IN_PKTS"]=1
        self.assertTrue(validate(x).all())
        for lo,hi in bounds:
            bad=x.copy()
            bad[lo]=bad[hi]+1
            self.assertFalse(validate(bad).any(),lo)
        for c in tcp+["ICMP_IPV4_TYPE"]:
            self.assertFalse(validate(x.assign(**{c:1})).any(),c)
        self.assertFalse(validate(x.assign(IN_PKTS=0)).any())
        self.assertFalse(validate(x.assign(PROTOCOL=6,TCP_FLAGS=1)).any())
        self.assertTrue(validate(x.assign(PROTOCOL=6,TCP_FLAGS=3,CLIENT_TCP_FLAGS=1,SERVER_TCP_FLAGS=2)).all())
        with self.assertRaises(ValueError): validate(x.drop(columns="MAX_TTL"))

    def test_groups(self):
        x=pd.DataFrame(0,index=range(4),columns=schema)
        x["Attack"]=["a","a","b","b"]
        x["IPV4_SRC_ADDR"]=[1,2,1,3]
        x["IPV4_DST_ADDR"]=[2,1,3,4]
        x["IN_PKTS"]=[1,2,3,4]
        x["PROTOCOL"]=[6,6,6,17]
        pair,p=allocate(x,41)
        self.assertEqual(pair[0],pair[1])
        self.assertEqual(p[0],p[1])
        t=fit(x.iloc[:3],0)
        z,names=encode(x,t)
        self.assertEqual(z[-1,names.index("PROTOCOL")+1],1)
        self.assertNotIn("MAX_TTL",names)
        self.assertEqual(len(set(row_ids(z))),4)

    def test_tie(self):
        self.assertEqual(metrics(np.array([1,0,0,1]),np.array([.9,.8,.7,.6]))["cutoff"],.9)

    def test_ig(self):
        m=torch.nn.Linear(1,1)
        with torch.no_grad():
            m.weight.fill_(1)
            m.bias.zero_()
        v=ig(m,np.ones(1,np.float32),np.zeros(1,np.float32))
        self.assertAlmostEqual(v[0],1/(1+np.exp(-1))-.5,places=5)

    def test_projections(self):
        for k in ["0","3","1"]:
            d=root/k/"41"
            r=fixture(pd.read_parquet(d/"train.parquet"),json.loads((d/"transform0.json").read_text()))
            print(k,r)
            self.assertGreaterEqual(r["n"],100000)
            self.assertGreater(r["invalid_before"],0)
            self.assertEqual(r["violations"]+r["after_roundtrip"],0)

if __name__=="__main__": unittest.main()

