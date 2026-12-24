"""Validation-only check of float32 split-boundary equivalence."""
from a2_pilot import *
from b1_train import encode
import shap

def align(obj):
    # Largest representable input <= sklearn's double split.
    h=obj.model.thresholds
    v=h.astype(np.float32)
    h[:]=np.where(v>h,np.nextafter(v,np.float32(-np.inf)),v)

if __name__=="__main__":
    d=root/"0"/"41"
    (tr,va),t,(x,z)=data(d,0)
    model=load_model(d,0,"rf",x.shape[1])
    bg=np.random.default_rng(41).choice(len(x),100,replace=False)
    obj=shap.TreeExplainer(model,data=x[bg],model_output="probability",feature_perturbation="interventional")
    h=obj.model.thresholds
    v=h.astype(np.float32)
    f=obj.model.features
    i,j=np.where((v>h)&(f>=0))
    samples=z[:40].copy()
    # Compare validation records placed on split boundaries, with model probabilities fixed.
    rng=np.random.default_rng(41)
    for a in samples:
        for n in rng.choice(len(i),80):
            a[f[i[n],j[n]]]=v[i[n],j[n]]
    p=score(model,samples)
    def residual():
        vals=obj.shap_values(samples,check_additivity=False)[:,:,1]
        return abs(obj.expected_value[1]+vals.sum(1)-p)
    before=residual()
    align(obj)
    after=residual()
    save(local/"boundary.json",dict(before=before.tolist(),after=after.tolist(),n=len(samples)))
    print(before.max(),after.max(),(before>=1e-4).sum(),(after>=1e-4).sum())

