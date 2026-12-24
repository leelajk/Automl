# Run from backend/ after creating results/all_first_model.csv as in the README.
import pandas as pd,numpy as np,itertools,analyze_control_experiment as a
for k in ('DISTANCE_CATEGORICAL_FIELDS','DISTANCE_BOOLEAN_FIELDS','DISTANCE_NUMERIC_FIELDS'): print(k,getattr(a,k))
S=np.array(list(itertools.product([1,-1],repeat=10)))
def run(path,modes):
    d=pd.read_csv(path)
    if 'condition' not in d: print(list(d.columns))
    for m in modes:
        x=d[d.decision_mode==m]; res={}; fl={}
        for ds,g in x.groupby('dataset'):
            rng={}
            for f in a.DISTANCE_NUMERIC_FIELDS:
                if f in g:
                    v=pd.to_numeric(g[f],errors='coerce').dropna()
                    if len(v) and v.max()>v.min(): rng[f]=v.max()-v.min()
            B=[r for _,r in g[g.condition=='baseline'].iterrows()]
            fl[ds]=np.mean([a._gower_distance(p,q,rng) for p,q in itertools.combinations(B,2)])
            for c in ('simplicity','accuracy','recall'):
                res.setdefault(c,{})[ds]=np.mean([np.mean([a._gower_distance(r,b,rng) for b in B]) for _,r in g[g.condition==c].iterrows()])
        f=np.array([fl[k] for k in sorted(fl)])
        for c,v in res.items():
            y=np.array([v[k] for k in sorted(v)]); z=y-f; assert len(z)==10
            p=np.mean(np.abs(S@z/10)>=abs(z.mean())-1e-12)
            bs=np.random.default_rng(12345).choice(z,(10000,10)).mean(1)
            print(m,c,'goal %.3f floor %.3f diff %+.3f CI %+.3f %+.3f p %.3f'%(y.mean(),f.mean(),z.mean(),*np.percentile(bs,[2.5,97.5]),p))
run('../results/all_first_model.csv',['llm','deterministic','random']); print('second'); run('../results/res_v2_alt_combined.csv',['llm'])