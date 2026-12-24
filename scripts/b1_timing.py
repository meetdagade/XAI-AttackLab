"""Component costs only. Never generates or evaluates a candidate."""
from b1_rules import validate,schema
from b1_source import root,save
import pandas as pd
import numpy as np
import time,json

def bench(fn):
    fn()
    samples=[]
    for _ in range(20):
        t=time.perf_counter()
        fn()
        samples.append((time.perf_counter()-t)/320)
    return samples

for k in ["0","3","1"]:
    x=pd.read_parquet(root/k/"41"/"validation.parquet").iloc[:320][schema]
    assert len(x)==320
    a=x.select_dtypes(include="integer").to_numpy(float)
    extra=json.loads((root/"extended.json").read_text())["admitted"]
    save(root/k/"timings.json",dict(rounding=bench(lambda:np.rint(a)),
            primary=bench(lambda:validate(x)),extended=bench(lambda:validate(x,extra))))
