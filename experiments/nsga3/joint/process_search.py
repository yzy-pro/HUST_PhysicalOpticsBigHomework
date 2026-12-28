"""Joint length and width search with manufacturability screens before scoring."""
import json
import sys
from itertools import product
import numpy as np
import pandas as pd
from checks import require, summarize, POLS
from geometry import Graded,HERE
from optimize import evaluate,direct,METRICS
import sections
from process_modes import points,spec,path

def profiles(kind):
    stairs,cores,g,grid=spec(kind)
    us=sorted(set(s[0] for s in stairs),reverse=True)
    for a,b,c in product(*[[s for s in stairs if s[0]==w] for w in us]):
        for left,right in cores:
            t=(a,b,c)
            dx=np.diff([180]+[s[2] for s in t]+[left])
            dy=-np.diff([180]+[s[3] for s in t]+[right])
            change=np.r_[dx,dy]
            if change.min()<0:continue
            if kind=='wide' and any(0<v<20 for v in change):continue
            yield t,(left,right)
def library(kind,pts):
    stairs,cores,g,grid=spec(kind)
    sections.GRID=grid
    arr=[]
    for pt in pts:
        with np.load(path(kind,pt)) as f:
            sections.validate(f,pt,stairs,cores,4)
            arr.append((f['links'],f['n']))
    return arr

def study(kind,preview=False):
    stairs,cores,g,grid=spec(kind)
    pts=list(points(g))
    if preview:pts=[p for p in pts if path(kind,p).exists()]
    arr=library(kind,pts)
    ps=list(profiles(kind))
    families=np.array([[stairs.index(s)+1 for s in t] for t,c in ps])
    centers=1+len(stairs)+np.arange(len(cores))
    tab=(np.stack([x[0] for x in arr]),
         np.stack([-2*np.pi*(n[:,0]-n[:,1])/pt[-1] for (_,n),pt in zip(arr,pts)]),
         np.array([p[:3]==(0,g,g) for p in pts]),families,centers)
    def decode(x):
        t,(a,b)=ps[x[0]]
        return Graded(tuple(s[0] for s in t),tuple(int(v)*20 for v in x[2:5]),
                      180,int(x[5])*20,a,b,tuple(s[2] for s in t),tuple(s[3] for s in t))
    # Keep H lengths and vary the third step in the H/G comparison.
    if kind=='mix':
        lengths=np.array([[20,20,t,470] for t in range(20,151)])
    else:
        lengths=np.array(list(product((20,40,60),(20,40,60),(20,45,65,90,120),range(450,901,10))))
        lengths=lengths[2*lengths[:,:3].sum(axis=1)+lengths[:,3]<=1100]
    def best(x):
        y=evaluate(x,*tab)
        # Prefer the strongest worst-case ER among rows satisfying both IL and nominal ER.
        order=np.lexsort((-y[:,2],y[:,1],-y[:,0],y[:,3]<25,y[:,1]>.4))
        return x[order[0]],y[order[0]]
    cand=[]
    offsets=np.array(list(product((-1,0,1),repeat=4)))
    for k,(family,core) in enumerate(ps):
        x,y=best(np.column_stack((np.tile([k,cores.index(core)],(len(lengths),1)),lengths)))
        if kind=='wide':
            for step in [8,4,2,1]:
                for _ in range(4):
                    z=x+np.column_stack((np.zeros((len(offsets),2),int),offsets*[step,step,step,2*step]))
                    z=z[((z[:,2:5]>=20)&(z[:,2:5]<=150)).all(axis=1)&(z[:,5]>=450)&
                        (2*z[:,2:5].sum(axis=1)+z[:,5]<=1100)]
                    old=x
                    x,y=best(z)
                    if np.array_equal(old,x):break
        cand.append(dict(id=k,**decode(x).as_json(),**dict(zip(METRICS,y))))
    d=pd.DataFrame(cand)
    d['graded']=d.right_steps.map(lambda r:min(r)<180)
    d['pass_il']=d.max_il<=.4
    d['pass_nom']=d.nom_er>=25
    d=d.sort_values(['pass_il','pass_nom','min_er','max_il','min_target'],ascending=[False,False,False,True,False])
    print(kind,len(ps),len(lengths),len(pts),d.head(3).to_string(index=False))
    if preview:return
    d.to_csv(HERE/f'{kind}_leaders.csv',index=False)
    def at(r):
        return Graded(**{k:tuple(r[k]) if isinstance(r[k],list) else int(r[k]) for k in Graded.__dataclass_fields__})
    if kind=='wide':
        chosen={'W':at(d.iloc[0])}
    else:
        from geometry import device
        from dataclasses import replace
        h=device('H')
        g0=Graded(**vars(h),left_steps=(180,180,180),right_steps=(170,170,160))
        chosen={'H0':replace(g0,right_steps=(180,180,180)), 'HG':g0, 'J':at(d[d.graded].iloc[0])}
    rows=[]
    for key,dev in chosen.items():
        for (L,n),(dh,gx,gy,wl) in zip(arr,pts):
            power=direct(dev,L,n,wl,stairs,cores)
            for j,p in enumerate(POLS):
                t,s=power[1-j,j],power[j,j]
                require(0<t+s<=1.00001,'invalid modal power')
                rows.append([key,dh,gx,gy,wl,p,t,s,10*np.log10(t/s),t/(t+s),-10*np.log10(t+s)])
    m=pd.DataFrame(rows,columns=['design','dh','gx','gy','lambda_nm','pol','target','residual','er_db','pce','il_db'])
    v=summarize(m,['design','dh','gx','gy'],[1530,1550,1565])
    for k in ['W'] if kind=='wide' else ['J']:
        r=d.iloc[0] if k=='W' else d[d.graded].iloc[0]
        q=m[m.design==k]
        np.testing.assert_allclose([q.er_db.min(),q.il_db.max(),q.target.min()],[r.min_er,r.max_il,r.min_target],atol=1e-8,rtol=0)
    m.to_csv(HERE/f'{kind}_band.csv',index=False)
    v.to_csv(HERE/f'{kind}_summary.csv',index=False)
    print(v[['design','dh','gx','gy','min_er_db','max_il_db','basic']].round(5).to_string(index=False))
    dest=HERE/f'{kind}_selected.json'
    val={k:x.as_json() for k,x in chosen.items()}
    if dest.exists():require(json.loads(dest.read_text())==val,'frozen geometry changed')
    else:dest.write_text(json.dumps(val,indent=2)+'\n')
if __name__=='__main__':
    study(sys.argv[1],'--preview' in sys.argv)
