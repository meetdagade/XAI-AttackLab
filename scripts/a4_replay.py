"""Verify the parameterized budget at the original central cell on validation only."""
from a4_run import data,get_model,local,read,directory,arms,names,out,np,pd
from a4_variants import variant

def main():
    rows=[]
    for k in ['1','3']:
        s=66
        d=local/k/str(s)
        (tr,va),t,(x,z)=data(d,0)
        model,cut=get_model(d,'mlp',x.shape[1])
        study=variant(tr,x,t,model,s,cut,'b320r10',320)
        folder=directory('pilot',k,s,'primary')
        cases=list(read(folder/'coverage.json')['pairs'])[:2]
        for case in cases:
            a=read(folder/f'{case}.json')
            i=va.index.get_loc(int(case))
            q,trace=study.case(va.iloc[i],z[i],a['score'],.1,[v for v in arms if v!='CAPGD-extended'])
            with np.load(folder/f'{case}.npz') as old:
                for f,v in trace.items():assert np.array_equal(old[f],v,equal_nan=True),f
            for arm,v in q['arms'].items():assert a['arms'][arm].get('D')==v.get('D')
            rows.append(dict(dataset=names[k],seed=s,validation_case=len(rows)+1,arms=len(q['arms']),matched_arrays=len(trace)))
    pd.DataFrame(rows).groupby(['dataset','seed'],sort=False,as_index=False).agg(
        checks=('validation_case','size'),arm_checks=('arms','sum'),matched_arrays=('matched_arrays','sum')).to_csv(out/'central_replay.csv',index=False)
if __name__=='__main__':main()
