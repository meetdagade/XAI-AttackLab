"""Count archive support before filtering, fitting or scoring."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from a3_source import base, root, pd, np, json, zipfile, sha, save, Path, art
local = Path('data/a4')
out = Path('results/a4')
names = {'0':'UNSW','3':'CIC','1':'ToN'}

def pairs(df):
    return {tuple(sorted((a.encode(),b.encode()))) for a,b in df[art[0]].itertuples(index=False,name=None)}

def census(k):
    dest=local/k
    dest.mkdir(parents=True,exist_ok=True)
    if (dest/'census.json').exists():
        return json.loads((dest/'census.json').read_text())
    prev=[Path("data/build1")/k,root/k]
    known=set.union(*(pairs(pd.read_parquet(p/'pool.parquet',columns=art[0])) for p in prev))
    used=set.union(*(set(pd.read_parquet(p/'draw.parquet',columns=[]).index) for p in prev))
    old=set()
    hits=Counter()
    meta=json.loads((base/f'{k}.sample.json').read_text())
    path=base/f'{k}.zip'
    assert sha(path)==meta['zip_sha256']
    with zipfile.ZipFile(path) as z,z.open(meta['member']) as f:
        next(f)
        for i,row in enumerate(f,1):
            positive=row.rstrip().rsplit(b',',2)[1]==b'1'
            if not positive and i not in used: continue
            a,b=row.split(b',',5)[2:5:2]
            pair=(a,b) if a<b else (b,a)
            if i in used: old.add(pair)
            if positive: hits[pair]+=1
    assert i==meta['rows'] and known<=old
    record=dict(dataset=names[k],archive_rows=i,positive_pairs=len(hits),prior_pool_pairs=len(known),prior_draw_pairs=len(old))
    for tag,excl in [('pool',known),('draw',old),('all',set())]:
        remain=[v for p,v in hits.items() if p not in excl]
        record[tag+'_available_pairs']=len(remain)
        record[tag+'_positive_rows']=sum(remain)
        record[tag+'_capped_upper_bound']=sum(min(v,20) for v in remain)
    save(dest/'census.json',record)
    print(record,flush=True)
    return record

if __name__=='__main__':
    out.mkdir(exist_ok=True)
    with ProcessPoolExecutor(2) as pool:
        pd.DataFrame(list(pool.map(census,names))).to_csv(out/'support.csv',index=False)
