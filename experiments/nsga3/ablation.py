"""Hold the footprint and core fixed to separate step length and width effects."""
from selection import *

def run():
    rows=[]
    x=vector('B')
    for label,ws in [('B', x[:3]),('U', U[:3])]:
        for length in ['B','equal']:
            y=x.copy()
            y[:3]=ws
            if length=='equal':
                y[3:6]=sum(x[3:6])//3
            assert dims(x)[6:]==dims(y)[6:]
            rows.append((label,length,y))
    Y=np.stack([r[-1] for r in rows])
    d=frame(Y,evaluate(Y,*tables(CASES)))
    d.insert(0,'width_source',[z[0] for z in rows])
    d.insert(1,'length_source',[z[1] for z in rows])
    d['nom_er']=evaluate(Y,*tables([c for c in CASES if c[:2]==('same',0)]))[:,0]
    d.to_csv(ROOT/'ablation.csv',index=False)
    print(d.round(6).to_string(index=False))
    # Compare only matching wavelengths with 3D validation.
    m=pd.read_csv(ROOT/'model.csv')
    raw=pd.read_csv(ROOT/'C_band.csv')
    raw['case']=np.where(raw.gy==52,'vertical','same')
    raw=raw.rename(columns={'design':'key','lambda_nm':'wl'})
    q=m.merge(raw,on=['key','case','dh','wl','pol'],validate='1:1')
    assert len(q)==60
    s=q.groupby(['key','case']).agg(er_model=('er','min'),er_fdtd=('er_db','min'),
        il_model=('il','max'),il_fdtd=('il_db','max'),power_model=('target_x','min'),
        power_fdtd=('target_y','min')).reset_index()
    s['power_fdtd']*=100
    s.to_csv(ROOT/'matched.csv',index=False)
    print(s.round(5).to_string(index=False))
if __name__=='__main__':run()
