"""A3 measurement variants. BudgetStudy.case mirrors A3 with variable slot counts.
Only the five specified grid arms are retained. The central cell uses A3 receipts.
"""
from a3_engine import (Study,np,torch,idx,schema,rules,extra,hard,gradarms,tcp,bounds,
                       diagnostics,compare,drift,validate,pd,score,time,art,psutil,mass)

def variant(tr,x,t,model,s,cut,tag,b):
    cls=InputStudy if tag=='gxi' else BudgetStudy if tag.startswith('b') and tag!='benign' else Study
    obj=cls(tr,x,t,model,'mlp','ig',s,cut)
    obj.slots=b
    if tag=='benign':
        obj.base=torch.tensor(x[tr.Label.values==0].mean(0,dtype=float),dtype=torch.float32)
        obj.target=obj.eval(x[np.flatnonzero(tr.Label.values==0)[:1]],[s])[0][0]
    return obj

class InputStudy(Study):
    def eval(self,z,seeds,clean=None,grad=False):
        x=torch.from_numpy(z).requires_grad_()
        g=torch.autograd.grad(self.model(x).sigmoid().sum(),x,create_graph=grad)[0]
        v=(g*x).double()
        a=torch.zeros(len(z),len(self.f),dtype=torch.float64).index_add(1,self.mapping,v)
        direction=None
        if grad:
            b=a.abs()
            loss=(b/b.sum(1,keepdim=True).clamp_min(1e-30)-torch.tensor(mass(clean)[:-1])).abs().sum()
            direction=torch.autograd.grad(loss,x)[0][:,:len(self.num)].sign().numpy()
        return a.detach().numpy(),direction

class BudgetStudy(Study):
    def case(self,row,z,p,r,which,step=.5,iters=20):
        slots=self.slots
        raw=row[schema].to_numpy(float)
        n=len(self.j)
        orig=raw[self.j]
        key=[self.seed,int(row.name)]
        seeds=np.random.SeedSequence(key).generate_state(slots+80)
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
        noise=repeated(z,seeds[slots+1:slots+21])
        traces["noise"]=noise
        fresh=repeated(z,seeds[slots+21:slots+41])
        traces["fresh"]=fresh
        info=dict(source=int(row.name),family=row.Attack,score=float(p),primary=primary,extended=extended,
                  before=diagnostics(raw),noise=[compare(clean,a) for a in noise],arms={})
        stream=np.random.default_rng(key).uniform(-r,r,(slots,n))*self.free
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
            assert arm in {"PGD", "PGDnumeric", "PGDnumeric-frozen-blocks", "CAPGD", "RS+repair"}
            continuous=arm in ("continuous","PGD")
            records=[]
            adaptive=arm in gradarms
            width=slots//iters if adaptive else slots
            u=stream[:width].copy()
            lr=np.full((width,1),step*r)
            best=np.full(width,-np.inf)
            elite=u.copy()
            for lo in range(0,slots,width):
                b,q,dist=decode(u,continuous,arm in hard)
                ok,tests=accept(b,q,dist,arm)
                P=np.full(width,np.nan)
                A=np.full((width,len(clean)),np.nan)
                direction=np.zeros_like(u)
                if ok.any():
                    P[ok]=score(self.model,q[ok])
                    A[ok],g=self.eval(q[ok],seeds[1+lo:1+lo+width][ok],clean,adaptive)
                    if g is not None: direction[ok]=g
                    assert np.isfinite(A[ok]).all() and np.isfinite(P[ok]).all()
                D=drift(clean,A)
                obj=D.copy()
                records.append((b,q,dist,P,A,D,obj,ok))
                fitness=np.where(ok,obj,-np.inf)
                if adaptive:
                    improve=fitness>best
                    elite[improve]=u[improve]
                    best=np.maximum(best,fitness)
                    if (lo//width+1)%4==0:
                        lr[~improve]*=.5
                        u[~improve]=elite[~improve]
                    u=np.clip(u+direction*lr*self.free,-r,r)
            B,Q,L,P,A,D,O,ok=[np.concatenate(t) for t in zip(*records)]
            assert len(P)==slots
            selected=ok&(P>=self.cut)
            def pick(mask): return int(np.argmax(np.where(mask,D,-np.inf))) if mask.any() else None
            i,j=pick(selected),pick(ok)
            prefix=arm+"_"
            traces[prefix+"path"]=np.c_[L,P,D,O,ok]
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
                paired=repeated(Q[i],seeds[slots+21:slots+41])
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
                ctrl=repeated(z,seeds[1:slots+1])

                traces["control"]=ctrl
                h=int(drift(clean,ctrl).argmax())
                info["control"]=dict(slots=len(ctrl),chosen=h,selected=compare(clean,ctrl[h]),
                                     reps=[compare(a,b) for a,b in zip(fresh,repeated(z,seeds[slots+21:slots+41]))])
                info["control_seconds"]=time.perf_counter()-start-result["seconds"]
            result["rss"]=psutil.Process().memory_info().rss
            info["arms"][arm]=result
        return info,traces
