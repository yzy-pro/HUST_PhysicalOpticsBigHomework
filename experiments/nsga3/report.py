"""Generate matching FDTD summaries from retained raw powers. No solver calls."""
from audit import read
from selection import *
def measured(keys,jobs,save=True,stem=''):
    frames=[]
    for k in keys:
        for h,g in jobs:
            for p in ('TE','TM'):
                frames.append(read(k+('gap' if g==52 else ''),h,p))
    x=pd.concat(frames,ignore_index=True)
    assert not x.duplicated(['design','dh','gy','pol','lambda_nm']).any()
    rows=[]
    for (k,g,h),q in x.groupby(['design','gy','dh']):
        e=q.loc[q.er_db.idxmin()]
        assert len(q)==16
        rows.append((k,g,h,e.er_db,e.pol,e.lambda_nm,q.il_db.max(),q.pce.min()*100,q.target.min()*100,
                     q.passed.sum(),q.reflected.max()*100,q.flux_difference.max()*100))
    s=pd.DataFrame(rows,columns=['key','gap_y','dh','min_er','worst_pol','worst_nm','max_il','min_pce_pct','min_target_pct','passed','reflection_max_pct','flux_diff_max_pct'])
    print(s.round(5).to_string(index=False))
    if save:
        x.to_csv(ROOT/(stem+'C_band.csv'),index=False)
        s.to_csv(ROOT/(stem+'comparison.csv'),index=False)
        rows=[]
        for a,b in itertools.combinations(keys,2):
            y=x[x.design==a].merge(x[x.design==b],on=['dh','gy','pol','lambda_nm'],validate='1:1')
            d=y[['dh','gy','pol','lambda_nm']].copy()
            d['a']=a
            d['b']=b
            d['target_gain_pp']=100*(y.target_x-y.target_y)
            d['il_reduction_db']=y.il_db_y-y.il_db_x
            d['er_gain_db']=y.er_db_x-y.er_db_y
            rows.append(d)
        z=pd.concat(rows,ignore_index=True)
        z.to_csv(ROOT/(stem+'paired.csv'),index=False)
        print(z.groupby(['a','b','gy','dh'])[['target_gain_pp','il_reduction_db','er_gain_db']].agg(['min','max']).round(4).to_string())
    return x,s

def verify_front():
    tab=tables(CASES)
    results=[]
    for label,maxlen in [('pareto',3000),('short',1200)]:
        d=pd.read_csv(ROOT/f'{label}.csv')
        assert (d[['t1','t2','t3']].max(axis=1)<=maxlen).all() and d.length.max()<=22000
        X=np.array([encode(r) for _,r in d.iterrows()])
        Y=evaluate(X,*tab)
        np.testing.assert_allclose(Y,d[COLS[-6:]].values,rtol=0,atol=1.e-8)
        # Independent exhaustive dominance comparison in the merged final populations
        F=Y[:,:3]*[-1,1,-1]
        nd=[not ((F<=q).all(axis=1)&(F<q).any(axis=1)).any() for q in F]
        assert np.all(d['rank'].eq(0).values==nd)
        history=pd.read_csv(ROOT/f'{label}_history.csv')
        assert len(history)==400
        pf=d[d['rank']==0]
        print(label,'proposals',int(history.new.sum()+4*144),'front',len(pf))
        for metric,sense in [('min_er',1),('max_il',-1),('min_target',1)]:
            y=pf.loc[(sense*pf[metric]).idxmax()]
            results.append([label,metric,*y[COLS]])
    d=pd.DataFrame(results,columns=['range','objective',*COLS])
    d.to_csv(ROOT/'extremes.csv',index=False)
    print(d.round(5).to_string(index=False))
if __name__=='__main__':
    if all(path(*q).exists() for q in CASES):verify_front()
    else:print("MODE cache absent: checking FDTD only")
    measured(['A','B','C','U','R'],[(0,50),(-2,52)])
    measured(['B','U','R'],[(-2,50),(0,50),(2,50)],stem='film_')
