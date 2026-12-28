"""Hold-out checks for process bias, nonvertical walls and transverse overlay.
Trapezoids are drawn in the xy plane and extruded along z. A positive angle
widens the base at fixed top CD. The input and output stack drift together.
"""
import sys
import numpy as np
import pandas as pd
from checks import require
from geometry import HERE,device
from sections import setup_fde,extract,overlap,start,NM,CACHE

TRIALS = [
    ('reference',0,0,0),('offset+',5,0,0),('offset-',-5,0,0),
    ('grow',0,5,0),('shrink',0,-5,0),('tilt1',0,0,1),
    ('tilt2',0,0,2),('combined',5,2,1),
]
def plane(x0,x1,y0,y1,dx,bias,deg):
    # All top wires shift together. CD bias is per edge.
    t=dx if y0>0 else 0
    lo,hi=x0+t-bias,x1+t+bias
    r=(y1-y0)*np.tan(np.deg2rad(deg))
    require(lo<hi,'vanishing Si')
    return np.array([[lo-r,y0],[hi+r,y0],[hi,y1],[lo,y1]])
def cross_sections(d,gap,offset,bias,tilt):
    boxes=d.boxes((0,gap,gap))
    bounds=[d.length/2+1500,*d.edges(),0]
    for a,b in zip(bounds,bounds[1:]):
        z=(a+b)/2
        active=[plane(*v[:4],offset,bias,tilt) for v in boxes.values() if v[4]<z<v[5]]
        require(len(active)==(3 if b==0 else 4),'section count')
        for y in (0,180+gap):
            layer=sorted([r for r in active if r[0,1]==y],key=lambda r:r[0,0])
            if len(layer)==2:
                require(layer[1][0,0]-layer[0][1,0]>0,'closed gap')
        yield active
def solve(app,d,gap,trial,wl,step):
    name,offset,bias,tilt=trial
    app.newproject()
    setup_fde(app,step)
    for j in range(1,5):
        app.setnamed(f'wire{j}','enabled',0)
    for ax in 'xy':
        app.setnamed('core_grid',ax+' span',600*NM)
    app.select('FDE')
    app.setanalysis('wavelength',wl*NM)
    ns=[];mats=[]
    for j,polys in enumerate(cross_sections(d,gap,offset,bias,tilt)):
        if j:
            app.switchtolayout()
            for i in range(4):
                app.setnamed('rail'+str(i),'enabled',0)
        for i,verts in enumerate(polys):
            k='rail'+str(i)
            if not j:app.addpoly(name=k,index=3.476,x=0.,y=0.,z=0.,z_span=2000*NM)
            app.setnamed(k,'enabled',1)
            app.setnamed(k,'vertices',verts*NM)
            np.testing.assert_allclose(app.getnamed(k,'vertices')/NM,verts,atol=1e-5)
        n,te,f,axes,area=extract(app)
        if not j:
            purity=[te.max(),te.min()]
            if min(te)>=.10 or max(te)<=.90:
                return dict(te=purity,valid=False)
            old=[f[np.argmax(te)],f[np.argmin(te)]]
            grid=axes
        else:
            for a,b in zip(axes,grid):
                np.testing.assert_allclose(a,b,atol=1e-15,rtol=0)
            mats.append(overlap(f,old,area))
            old=f
            ns.append(n)
    return dict(te=purity,n=ns,links=mats,valid=True)
def read(d,data,wl):
    links=data['links']
    D=[np.diag(np.exp(-2j*np.pi*t*(n-n[1])/wl)) for t,n in zip((*d.steps,d.core),data['n'],strict=True)]
    M=np.eye(2,dtype=complex)
    for i in range(4):
        M=D[i]@links[i]@M
    for i in range(3,-1,-1):
        M=links[i].conj().T@M
        if i:M=D[i-1]@M
    return abs(M)**2
def main(key,step=4):
    root=CACHE/('stress' if step==4 else 'stress2')/key
    root.mkdir(parents=True,exist_ok=True)
    d=device(key)
    gap=80 if key=='W' else 50
    jobs=[(trial,w,root/f'{trial[0]}_{w}.npz') for trial in (TRIALS if step==4 else TRIALS[:3]) for w in ([1550,1530,1565] if step==4 else [1550])]
    todo=[q for q in jobs if not q[-1].exists()]
    if todo:
        with start('MODE') as app:
            for trial,wl,dest in todo:
                print(key,trial,wl,flush=True)
                result=solve(app,d,gap,trial,wl,step)
                np.savez_compressed(dest,**result,geo=str(d),trial=trial,wl=wl)
    rows=[]
    for trial,wl,dest in jobs:
        name,x,b,t=trial
        clearance=gap-2*b-360*np.tan(np.deg2rad(t))
        with np.load(dest) as f:
            require(str(f['geo'])==str(d) and f['wl']==wl and tuple(f['trial'])==tuple(map(str,trial)),'stale case')
            base=[key,name,x,b,t,clearance,clearance>=70,wl,*f['te']]
            if not f['valid']:
                rows.append(base+['ambiguous',None,None,None,None])
                continue
            P=read(d,f,wl)
            for j,pol in enumerate(['TE','TM']):
                a,s=P[1-j,j],P[j,j]
                require(0<a+s<=1.00001,'power')
                rows.append(base+[pol,a,s,10*np.log10(a/s),-10*np.log10(a+s)])
    table=pd.DataFrame(rows,columns=['design','trial','offset_nm','edge_bias_nm','angle_deg','gap_base_nm',
                        'space70','wl_nm','te_high','te_low','pol','target','residual','er_db','il_db'])
    table.to_csv(HERE/f'stress_{key}_d{step}.csv',index=False)
    print(table.groupby('trial').agg({'gap_base_nm':'min','er_db':['min','count'],'il_db':'max'}))
if __name__=='__main__':
    for k in sys.argv[1:]:
        main(k)
        main(k,2)
