"""Archive-only sampling. No fit, predictions or attribution access."""
import socket, sys, io
from collections import defaultdict
from array import array
from a4_census import local, pairs, names, base, art, root, Path, json, np, pd, sha, save, zipfile
from a3_source import times, parse

def previous(k):
    return [Path('data/build1')/k,root/k]

def numeric_ips(x):
    for c in art[0]:
        x[c]=x[c].map({s:int.from_bytes(socket.inet_aton(s),'big') for s in x[c].unique()}).astype('uint32')
    return x

def draw(k,strict):
    dest=local/k/('strict' if strict else 'repeat')
    dest.mkdir(exist_ok=True)
    if (dest/'counts.json').exists():return
    prev=previous(k)
    known=set.union(*(pairs(pd.read_parquet(p/'pool.parquet',columns=art[0])) for p in prev))
    used=set.union(*(set(pd.read_parquet(p/'draw.parquet',columns=[]).index) for p in prev))
    used.update(np.load(root/k/'scout_full.npy').tolist())
    meta=json.loads((base/f'{k}.sample.json').read_text())
    path=base/f'{k}.zip'
    assert sha(path)==meta['zip_sha256']
    targets=defaultdict(lambda:array('I'))
    negatives=array('I')
    with zipfile.ZipFile(path) as z:
        with z.open(meta['member']) as f:
            header=next(f)
            for i,row in enumerate(f,1):
                if i in used:continue
                a,b=row.split(b',',5)[2:5:2]
                pair=(a,b) if a<b else (b,a)
                if strict and pair in known:continue
                if row.rstrip().rsplit(b',',2)[1]==b'1':targets[pair].append(i)
                else:negatives.append(i)
        assert i==meta['rows']
        rng=np.random.default_rng(66)
        def sample(a,n):
            return rng.choice(np.asarray(a),min(n,len(a)),replace=False)
        positives=np.concatenate([sample(a,12000) for a in targets.values()])
        ids=np.sort(np.r_[sample(negatives,200000),sample(positives,150000)])
        assert used.isdisjoint(ids.tolist())
        buf=io.BytesIO()
        buf.write(header)
        it=iter(ids.tolist())
        nxt=next(it)
        with z.open(meta['member']) as f:
            next(f)
            for i,row in enumerate(f,1):
                if i==nxt:
                    buf.write(row)
                    nxt=next(it,None)
                    if nxt is None:break
        assert nxt is None
    buf.seek(0)
    x=parse(buf)
    x.index=pd.Index(ids,name='source')
    log=x[['Label','Attack']].copy()
    log['reason']='retain'
    def drop(mask,why):
        nonlocal x
        log.loc[x.index[mask],'reason']=why
        x=x.loc[~mask].copy()
    drop(x.isna().any(axis=1)|~np.isfinite(x.select_dtypes('number')).all(axis=1),'incomplete')
    fields=[c for c in x if c not in times+sum(art,[])+['Label','Attack']]
    for p in [base/f'{k}.csv',*(v/'pool.parquet' for v in prev)]:
        prior=parse(p)[fields] if p.suffix=='.csv' else pd.read_parquet(p,columns=fields)
        matched=x[fields].reset_index().merge(prior.drop_duplicates(),on=fields)['source']
        drop(x.index.isin(matched),'previous_input')
        del prior
    drop(x.groupby(fields,sort=False).Label.transform('nunique')>1,'conflict')
    x['families']=x.Attack
    drop(x.duplicated(fields),'duplicate')
    overlap=len(known & pairs(x))
    assert not strict or not overlap
    x=numeric_ips(x)
    x.to_parquet(dest/'pool.parquet')
    log.to_parquet(dest/'draw.parquet')
    pos=x[x.Label==1][art[0]].to_numpy()
    counts=np.unique(np.sort(pos,axis=1),axis=0,return_counts=True)[1]
    rec=dict(dataset=names[k],strict=strict,old_pairs=overlap,prior_ids=0,draw=len(log),**log.reason.value_counts().to_dict(),
             positive_pairs=len(counts),positive_rows=len(pos),capped_upper_bound=np.minimum(counts,20).sum(),
             pool=sha(dest/'pool.parquet'),archive=sha(path))
    save(dest/'counts.json',rec)
    print(rec,flush=True)

if __name__=='__main__':
    for k in sys.argv[2:]:draw(k,sys.argv[1]=='strict')
