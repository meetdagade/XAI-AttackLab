import numpy as np
from xai_attacklab.strict_flow import StrictFlowEngine, canonicalize


def test_strict_full_vector_large_sample():
    names = ['dur','spkts','dpkts','sbytes','dbytes','sloss','dloss','smean','dmean','rate','sload','dload','proto_tcp','stcpb']
    ix = {n:i for i,n in enumerate(names)}
    size = len(names)
    engine = StrictFlowEngine(names, np.zeros(size), np.array([1,10,10,1000,1000,10,10,100,100,100,10000,10000,1,1e9]),
                              np.zeros(size), np.full(size,1e12), np.array([1,2,3,4,5,6,7,8,13]),
                              np.array([0,1,3,5]), np.array([2,4,6,12,13]),np.array([12]))
    rng=np.random.default_rng(42)
    moved=0
    for _ in range(5000):
        x=canonicalize([rng.uniform(.1,3),10,4,500,200,1,0,0,0,0,0,0,1,4294967291],ix)
        eps=float(rng.choice([.05,.1,.25,.5,1]))
        y=engine.project(x,engine.encode(x)+rng.uniform(-eps,eps,size),eps)
        assert y is not None
        assert not engine.validate(x,y,eps)
        assert y[-1]==4294967291
        moved += np.any(y!=x)
        y[ix['rate']]+=1
        assert 'identity:rate' in engine.validate(x,y,eps)
    assert moved>1000
