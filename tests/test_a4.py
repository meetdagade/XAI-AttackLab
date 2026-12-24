"""Deterministic checks of paired aggregation and small-sample confidence sets."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import a4_stats as st

def test_fieller():
    x=np.ones(5)
    assert st.fieller(x,x,2)==('bounded',1.,1.)
    a,l,h=st.fieller(x,np.array([-1.,1.,0.,-1.,1.]),2)
    assert a=='outside' and l<0<h
    assert st.fieller(x,x*0,2)[0]=='empty'
    assert st.fieller(x*0,x*0,2)[0]=='all'

def test_decisions():
    row=dict(n=10,total=10,estimate=1,nested_lo=.88,nested90_lo=.9,nested90_hi=1.1)
    assert st.decision(row)=='equivalent'
    row.update(estimate=1.2,nested_lo=1.1,nested90_lo=1.15,nested90_hi=1.25)
    assert st.decision(row)=='inconclusive'
    row.update(nested_lo=1.10001)
    assert st.decision(row)=='material'
    row.update(n=9)
    assert st.decision(row)=='withheld'

def test_signed_shares_and_weights(monkeypatch):
    monkeypatch.setattr(st,'B',1000)
    index=pd.MultiIndex.from_tuples([(1,'a',1),(1,'a',2),(1,'b',3),(2,'c',4)],names=['seed','pair','source'])
    w=pd.DataFrame({st.P:[.6,.6,.4,.2],st.N:.2,st.F:.3,st.C:[.2,.2,.2,.1],st.R:.05},index=index)
    rows={x['measure']:x for x in st.infer(w,{})}
    assert np.isclose(rows['R_cont']['estimate'],.35/.15)
    assert np.isclose(rows['freeze_share']['estimate'],-.5)
    assert rows['total']['pair_invalid']>0
    assert rows['total']['nested_invalid']==0
    w.loc[(1,'a',1),st.N]=np.nan
    rows={x['measure']:x for x in st.infer(w,{})}
    assert rows['R_int']['decision']=='withheld'
    assert rows['R_cont']['n']==4 and rows['total']['n']==3
    w[st.C]=0.
    rows={x['measure']:x for x in st.infer(w,{})}
    assert rows['R_cont']['nested_invalid']==1000 and rows['R_cont']['decision']=='withheld'
