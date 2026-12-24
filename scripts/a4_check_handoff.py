"""Check source hashes, labels, indexed values and cross-file identities."""
from a4_reduce import Path,read,export,out,pd,np
from a4_handoff import source_digest
from a4_qc import csv as load
from collections import defaultdict
import csv

def verify():
    if not __debug__:
        raise RuntimeError("Evidence checks require assertions. Disable Python optimization.")
    facts=read(out/'paper_facts.json')
    seen=defaultdict(set)
    rows=[]
    for block in facts['blocks']:
        path=Path(block['source'])
        assert path.parent in (out,Path('results/a3')) and path.suffix=='.csv',path
        digest=source_digest(path)
        assert digest==block['sha256'],path
        label=block['label']
        assert label in ['confirmatory','post hoc','exploratory']
        with path.open(encoding='utf8',newline='') as f:
            header,*table=csv.reader(f)
        assert block['columns']==['csv_row']+header
        numbers=0
        for i,*vals in block['rows']:
            assert i not in seen[path] and len(vals)==len(header)
            seen[path].add(i)
            src=table[i-1]
            for a,b in zip(vals,src):
                if a is None:assert b==''
                elif isinstance(a,str):assert a==b
                else:
                    assert a==float(b) and np.isfinite(a)
                    numbers+=1
            rec=dict(zip(header,src))
            if 'label' in rec:assert rec['label']==label
            if path.parent==out and rec.get('dataset')=='UNSW' and rec.get('period') not in ['A2','A3']:
                assert label=='exploratory'
        rows.append(dict(source=path.as_posix(),label=label,indexed_rows=len(block['rows']),numeric_cells=numbers,sha256=digest))
    assert seen, "Empty evidence index"
    for path,ix in seen.items():
        with path.open(newline='',encoding='utf8') as f:assert ix==set(range(1,len(list(csv.reader(f)))))
    q=load('fig_ratios')
    assert len(q)==18 and q.query("label=='confirmatory'").shape[0]==4
    assert (q.query("period=='pooled'").splits==20).all()
    assert (q.query("period=='A4'").splits==15).all()
    assert q.fieller_set.eq('bounded').all() and q.nested_invalid.eq(0).all()
    for v in q.itertuples():
        assert np.isclose(v.estimate,v.numerator/v.denominator)
        assert v.nested_lo<=v.nested90_lo<=v.nested90_hi<=v.nested_hi
    d=load('fig_decomposition')
    for _,g in d.groupby(['period','dataset']):
        assert np.isclose(g.delta.sum(),g.total_gap.iloc[0]) and np.isclose(g.share.sum(),1.)
    s=load('fig_sensitivity')
    assert len(s)==27 and (s.groupby(['dataset','radius']).R_cont.diff().dropna()<0).all()
    assert len(load('table_generality'))==9
    assert load('fig_sampler').query("arm=='repair replay'").return_rate.isna().all()
    assert len(load('fig_defense'))==9
    r=load('relations')
    assert (r.passed+r.failed==r.rows).all() and r.query("relation=='all_primary'").failed.eq(0).all()
    v=load('naturalness')
    assert v.paired.eq(v.total).all() and (v.output_mean>v.real_mean).all()
    assert (v.pivot(index=['dataset','period'],columns='arm',values='output_mean').eval('CAPGD < PGDnumeric')).all()
    assert load('table_workload').constrained_violations.sum()==0
    assert load('split_audit').shape[0]==45
    export(pd.DataFrame(rows),'fact_checks')
    print(len(seen),'sources',sum(r['indexed_rows'] for r in rows),'rows',sum(r['numeric_cells'] for r in rows),'numbers verified')

if __name__=='__main__':verify()
