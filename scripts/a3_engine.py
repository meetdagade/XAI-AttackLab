"""Offline explanation stability on archived feature vectors only."""
from b1_train import np,torch,score,root,pd,read,encode,time
from b1_explain import compare,aggregate,explainer,top,mass
from b1_rules import bounds,schema,tcp,validate
from b1_source import art
import psutil

extra=read(root/"extended.json")["admitted"]
assert len(extra)==12
arms="PGD PGDnumeric CAPGD CAPGD-extended PGDnumeric-frozen-blocks RS+repair Mia Fataki".split()
hard=set(arms[2:4]+[arms[5]])
gradarms=set(arms[:5])
idx={c:j for j,c in enumerate(schema)}

def rules(x):
    a=dict(zip(schema,x.T))
    r={l+" <= "+h:a[l]<=a[h] for l,h in bounds}
    r["positive packets"]=a["IN_PKTS"]+a["OUT_PKTS"]>0
    c,s=a["CLIENT_TCP_FLAGS"],a["SERVER_TCP_FLAGS"]
    r["flags OR"]=(c==np.rint(c))&(s==np.rint(s))&(a["TCP_FLAGS"]==(c.astype(int)|s.astype(int)))
    r["nonTCP zeros"]=(a["PROTOCOL"]==6)|np.logical_and.reduce([a[k]==0 for k in tcp])
    r["ICMP quotient"]=a["ICMP_TYPE"]//256==a["ICMP_IPV4_TYPE"]
    for d in ("IN","OUT"):
        p,b=a[d+"_PKTS"],a[d+"_BYTES"]
        r[d+" bytes >= packets"]=b>=p
        for sign,word,k in [(">=","shortest","SHORTEST_FLOW_PKT"),("<=","longest","LONGEST_FLOW_PKT"),
                            (">=","min IP","MIN_IP_PKT_LEN"),("<=","max IP","MAX_IP_PKT_LEN")]:
            name=d+" bytes "+sign+" packets * "+word
            if name in extra: r[name]=b>=p*a[k] if sign==">=" else b<=p*a[k]
        r[d+" duration <= flow"]=a["DURATION_"+d]<=a["FLOW_DURATION_MILLISECONDS"]
        r[d+" zero packet implies zero bytes"]=(p!=0)|(b==0)
    return r

def diagnostics(x):
    a=dict(zip(schema,x))
    d=a["FLOW_DURATION_MILLISECONDS"]
    fail=dict(duration=d!=a["FLOW_END_MILLISECONDS"]-a["FLOW_START_MILLISECONDS"],ceiling=d>120000,
              bucket=sum(v for k,v in a.items() if k.startswith("NUM_PKTS_"))>a["IN_PKTS"]+a["OUT_PKTS"])
    for p in ["SRC_TO_DST_IAT_","DST_TO_SRC_IAT_"]:
        fail[p]=not a[p+"MIN"]<=a[p+"AVG"]<=a[p+"MAX"]
    for p,port in [("DNS_",53),("FTP_",21)]:
        fail[p]=port not in [a[k] for k in art[1]] and any(v for k,v in a.items() if k.startswith(p))
    return {k:int(v) for k,v in fail.items()}

def drift(a,b):
    v=np.abs(b.astype(float))
    z=v.sum(1,keepdims=True)
    return np.abs(np.column_stack([v/np.where(z,z,1),z==0])-mass(a)).sum(1)/2

class Study:
    def __init__(self,tr,x,t,model,kind,method,seed,cut):
        self.t,self.model,self.method,self.seed,self.cut=t,model,method,seed,cut
        self.names=encode(tr.iloc[:1],t)[1]
        self.f=t["features"]
        self.num=list(t["mu"])
        self.j=np.array([idx[c] for c in self.num])
        self.sd=np.array([t["sd"][c] for c in self.num])
        self.mu=np.array(list(t["mu"].values()))
        self.free=np.array([c not in sum(art,[]) for c in self.num])
        self.integer=np.array([tr[c].dtype.kind in "iu" for c in self.num])&self.free
        self.forward=np.array([c in ("IN_BYTES","IN_PKTS") or c.startswith("SRC_TO_DST_IAT_") for c in self.num])
        self.base=torch.tensor(x.mean(0,dtype=float),dtype=torch.float32)
        self.mapping=torch.tensor([self.f.index(c) for c in self.names])
        self.bg=np.random.default_rng(seed).choice(len(x),100,replace=False)
        if method=="tree":
            import shap
            from netflow_tree_check import align
            self.tree=shap.TreeExplainer(model,data=x[self.bg],model_output="probability",feature_perturbation="interventional")
            align(self.tree)
        else:
            self.ex=explainer(kind,method,model,x,self.names,seed,self.bg)
        self.target=self.eval(x[np.flatnonzero(tr.Label.values==0)[:1]],[seed])[0][0]

    def eval(self,z,seeds,clean=None,grad=False):
        if self.method=="tree":
            values=self.tree.shap_values(z,check_additivity=False)[:,:,1]
            errors=np.abs(self.tree.expected_value[1]+values.sum(1)-score(self.model,z))
            assert errors.max()<1e-4,errors.max()
            return np.array([aggregate(a,self.names,self.f) for a in values]),None
        if self.method!="ig":
            return np.array([aggregate(self.ex(a,int(s)),self.names,self.f) for a,s in zip(z,seeds)]),None
        x=torch.from_numpy(z).requires_grad_()
        delta=x-self.base
        pts=self.base+((torch.arange(64)+.5)/64)[None,:,None]*delta[:,None,:]
        y=self.model(pts).sigmoid()
        g=torch.autograd.grad(y.sum(),pts,create_graph=grad)[0]
        v=(g.mean(1)*delta).double()
        a=torch.zeros(len(z),len(self.f),dtype=torch.float64).index_add(1,self.mapping,v)
        direction=None
        if grad:
            b=a.abs()
            loss=(b/b.sum(1,keepdim=True).clamp_min(1e-30)-torch.tensor(mass(clean)[:-1])).abs().sum()
            direction=torch.autograd.grad(loss,x)[0][:,:len(self.num)].sign().numpy()
        return a.detach().numpy(),direction

    def case(self,row,z,p,r,which,step=.5,iters=20):
        raw=row[schema].to_numpy(float)
        n=len(self.j)
        orig=raw[self.j]
        key=[self.seed,int(row.name)]
        seeds=np.random.SeedSequence(key).generate_state(400)
        clean=self.eval(z[None],seeds)[0][0]
        assert np.isfinite(clean).all()
        checks=rules(raw[None])
        primary=all(v[0] for k,v in checks.items() if k not in extra)
        extended=all(v[0] for k,v in checks.items() if k in extra)
        def decode(u,continuous,repair):
            b=np.tile(raw,(len(u),1))
            val=orig+u*self.sd
            if not continuous:
                val[:,self.integer]=np.rint(val[:,self.integer])
            if repair or (adaptive and not continuous):
                val=np.where(np.abs(val-orig)>r*self.sd+1e-10,orig,val)
            b[:,self.j]=val
            if arm=="PGDnumeric-frozen-blocks":
                ids=[idx[k] for k in tcp[:3]+["ICMP_TYPE","ICMP_IPV4_TYPE"]]
                b[:,ids]=raw[ids]
            if repair:
                for low,high in bounds[1:]:
                    i,j=idx[low],idx[high]
                    bad=b[:,i]>b[:,j]
                    b[bad,i]=raw[i]
                    b[bad,j]=raw[j]
                for fields in [tcp,["ICMP_TYPE","ICMP_IPV4_TYPE"]]:
                    ids=[idx[k] for k in fields]
                    b[:,ids]=raw[ids]
                # Restore both totals and retransmissions together on any residual violation.
                bad=~np.logical_and.reduce([v for k,v in rules(b).items() if k not in extra])
                ids=[idx[k] for k in ["IN_PKTS","OUT_PKTS","IN_BYTES","OUT_BYTES"]]
                b[np.ix_(bad,ids)]=raw[ids]
                if arm=="CAPGD-extended":
                    tests=rules(b)
                    for name in extra:
                        d=name.split()[0]
                        fields=["DURATION_"+d,"FLOW_DURATION_MILLISECONDS"] if "duration" in name else [d+"_PKTS",d+"_BYTES"]
                        for label,field in [("longest","LONGEST_FLOW_PKT"),("shortest","SHORTEST_FLOW_PKT"),("min IP","MIN_IP_PKT_LEN"),("max IP","MAX_IP_PKT_LEN")]:
                            if label in name:fields.append(field)
                        ids=[idx[k] for k in fields]
                        b[np.ix_(~tests[name],ids)]=raw[ids]
                    b[~np.logical_and.reduce(list(rules(b).values()))]=raw
            q=np.tile(z,(len(u),1))
            q[:,:n]=(b[:,self.j]-self.mu)/self.sd
            dist=np.abs((b[:,self.j]-orig)/self.sd).max(1)
            return b,q,dist

        def accept(b,q,dist,arm):
            ok=dist<=r+1e-9
            tests=rules(b)
            if arm in hard:
                ok &= primary and (arm!="CAPGD-extended" or extended)
                dec=b.copy()
                v=q[:,:n].astype(float)*self.sd+self.mu
                v[:,self.integer]=np.rint(v[:,self.integer])
                dec[:,self.j[self.free]]=v[:,self.free]
                for checks in [tests,rules(dec)]:
                    ok &= np.logical_and.reduce([v for k,v in checks.items() if k not in extra or arm=="CAPGD-extended"])
            return ok,tests

        traces={"raw":raw,"z":z,"clean":clean,"target":self.target,"seeds":seeds}
        def repeated(v,ss):
            return self.eval(np.tile(v,(len(ss),1)),ss)[0]
        noise=repeated(z,seeds[321:341])
        traces["noise"]=noise
        fresh=repeated(z,seeds[341:361])
        traces["fresh"]=fresh
        info=dict(source=int(row.name),family=row.Attack,score=float(p),primary=primary,extended=extended,
                  before=diagnostics(raw),noise=[compare(clean,a) for a in noise],arms={})
        stream=np.random.default_rng(key).uniform(-r,r,(320,n))*self.free
        # Binding diagnostic only, no additional candidate evaluations.
        adaptive=False
        arm="numeric"
        tests=rules(decode(stream,False,False)[0])
        info["binding"]={k:int((~v).sum()) for k,v in tests.items()}
        for group in ["primary","extended"]:
            info["binding"][group]=int((~np.logical_and.reduce([v for k,v in tests.items() if group=="extended" or k not in extra])).sum())
        for arm in which:
            start=time.perf_counter()
            if arm=="CAPGD-extended" and not extended:
                info["extended_exclusion"]=1
                continue
            rng=np.random.default_rng(key+[9])
            continuous=arm in ("continuous","PGD")
            records=[]
            adaptive=arm in gradarms
            width=320//iters if adaptive else 16 if arm=="Mia" else 320
            u=stream[:width].copy()
            if arm=="Fataki":
                u=rng.random((320,n))*np.minimum(r,.1*np.abs(orig)/self.sd)*self.forward
                u[:,self.integer]=np.floor(u[:,self.integer]*self.sd[self.integer])/self.sd[self.integer]
            lr=np.full((width,1),step*r)
            best=np.full(width,-np.inf)
            elite=u.copy()
            for lo in range(0,320,width):
                evolve=arm=="Mia"
                b,q,dist=decode(u,continuous,arm in hard)
                ok,tests=accept(b,q,dist,arm)
                P=np.full(width,np.nan)
                A=np.full((width,len(clean)),np.nan)
                direction=np.zeros_like(u)
                if ok.any():
                    P[ok]=score(self.model,q[ok])
                    A[ok],g=self.eval(q[ok],seeds[1+lo:1+lo+width][ok],clean,adaptive and not evolve)
                    if g is not None: direction[ok]=g
                    assert np.isfinite(A[ok]).all() and np.isfinite(P[ok]).all()
                D=drift(clean,A)
                obj=D.copy()
                if arm=="Mia":
                    def ranks(a): return np.argsort(np.argsort(-np.abs(a),kind="stable"),kind="stable")
                    l1=np.abs(A-self.target).sum(1)/(np.abs(A).sum(1)+np.abs(self.target).sum()+1e-30)
                    obj=-.5*(l1+np.abs(ranks(A)-ranks(self.target)).sum(1)/(len(clean)**2//2))
                records.append((b,q,dist,P,A,D,obj,ok))
                fitness=np.where(ok,obj,-np.inf)
                if evolve:
                    order=np.argsort(-fitness,kind="stable")
                    parents=u[order[:width//2]]
                    a,c=parents[rng.integers(len(parents),size=(2,width))]
                    u=np.where(rng.random(u.shape)<.5,a,c)
                    u=np.where(rng.random(u.shape)<.15,stream[lo:lo+width],u)
                elif adaptive:
                    improve=fitness>best
                    elite[improve]=u[improve]
                    best=np.maximum(best,fitness)
                    if (lo//width+1)%4==0:
                        lr[~improve]*=.5
                        u[~improve]=elite[~improve]
                    u=np.clip(u+direction*lr*self.free,-r,r)
            B,Q,L,P,A,D,O,ok=[np.concatenate(t) for t in zip(*records)]
            assert len(P)==320
            selected=ok&(P>=self.cut)
            def pick(mask): return int(np.argmax(np.where(mask,D,-np.inf))) if mask.any() else None
            i,j=pick(selected),pick(ok)
            prefix=arm+"_"
            traces[prefix+"path"]=np.c_[L,P,D,O,ok]
            if arm=="Fataki":
                traces[prefix+"native"]=np.array([[compare(clean,a)[k] for k in ("jaccard","first")] if valid else [np.nan,np.nan] for a,valid in zip(A,ok)])
            if j!=None:
                traces[prefix+"any"]=B[j]
                traces[prefix+"any_signed"]=A[j]
            result=dict(slots=len(P),reject=int((~ok).sum()),chosen=i,any_index=j,preserve=int(i!=None),
                        any_score=float(P[j]) if j!=None else None,any_D=float(D[j]) if j!=None else None,
                        flip=int(j!=None and P[j]<self.cut),event=0,violations=0,
                        gradients=int(ok.sum()) if adaptive else 0)
            if i!=None:
                frame=pd.DataFrame(B[i:i+1],columns=schema)
                valid=bool(validate(frame,extra if arm=="CAPGD-extended" else ()).iloc[0])
                if arm in hard: assert valid
                traces[prefix+"return"]=B[i]
                traces[prefix+"signed"]=A[i]
                paired=repeated(Q[i],seeds[341:361])
                traces[prefix+"paired"]=paired
                reps=[compare(a,b) for a,b in zip(fresh,paired)]
                shared=np.array([c not in sum(art,[]) for c in self.f])
                result.update(violations=int(not valid),fractional=int(np.any(B[i,self.j[self.integer]]!=np.rint(B[i,self.j[self.integer]]))),
                              after=diagnostics(B[i]),distance=float(L[i]),shift=float(abs(P[i]-p)),prob=float(P[i]),
                              selected=compare(clean,A[i]),reps=reps,D=float(np.mean([m["D"] for m in reps])),
                              event=float(np.mean([m["change"] for m in reps])),shared=compare(clean[shared],A[i,shared]))
            result["seconds"]=time.perf_counter()-start
            # Identical seed stream for matched unchanged controls. Identical controls
            # are shared across arms. All slots execute.
            if "control" not in traces:
                ctrl=repeated(z,seeds[1:321])

                traces["control"]=ctrl
                h=int(drift(clean,ctrl).argmax())
                info["control"]=dict(slots=len(ctrl),chosen=h,selected=compare(clean,ctrl[h]),
                                     reps=[compare(a,b) for a,b in zip(fresh,repeated(z,seeds[341:361]))])
                info["control_seconds"]=time.perf_counter()-start-result["seconds"]
            result["rss"]=psutil.Process().memory_info().rss
            info["arms"][arm]=result
        return info,traces



