"""Power-normalized MODE projections for variable-width fixed-height stairs."""
from pathlib import Path
import sys,itertools,time,json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parents[1]/'src'))
from lum_geometry import start,NM
from project_modes import setup_fde,extract
from screen_transition import overlap
CACHE=ROOT/'mode'
CACHE.mkdir(exist_ok=True)
W=[180,*range(155,79,-5)]
# The first search stopped at 210 nm.  The robust Pareto front repeatedly hit
# that upper bound, so the next search keeps the old grid and adds 220/230 nm.
C=[180,190,195,200,205,210,220,230]
GEOMS=[('vertical',-2),('lateral',2),('same',0),('same',-2),('same',2),('both',-2),('both',2),('vertical',0),('lateral',0),('both',0),('vertical',2),('lateral',-2)]
CASES=[(g,h,w) for w in (1530,1565,1550) for g,h in GEOMS]
def path(g,h,w):
    return CACHE/f'{g}_{h}_{w}.npz'
def solve(a,g,h,w):
    gx=50+2*(g in ('lateral','both'))
    gy=50+2*(g in ('vertical','both'))
    a.newproject()
    setup_fde(a,4)
    for i in range(1,5):
        k=f'wire{i}'
        a.setnamed(k,'x',(-1 if i in (1,2) else 1)*(90+gx/2)*NM)
        if i in (1,4):
            a.setnamed(k,'y span',(180+h)*NM)
            a.setnamed(k,'y',(270+gy+h/2)*NM)
            np.testing.assert_allclose(a.getnamed(k,'y min')/NM,180+gy,atol=1e-6)
    a.select('FDE')
    a.setanalysis('wavelength',w*NM)
    n,te,port,axes,area=extract(a)
    assert min(te)<.1 and max(te)>.9
    ns=[n]
    fields=[[port[np.argmax(te)],port[np.argmin(te)]]]
    def read():
        n,_,f,grid,_=extract(a)
        assert n[0]>n[1]>1.444
        for u,v in zip(grid,axes):
            np.testing.assert_allclose(u,v,atol=1e-15,rtol=0)
        fields.append(f)
        ns.append(n)
    for width in W[1:]:
        a.switchtolayout()
        a.setnamed('wire4','x max',(gx/2+width)*NM)
        np.testing.assert_allclose(a.getnamed('wire4','x span')/NM,width,atol=1e-6)
        read()
    for width in C:
        a.switchtolayout()
        a.setnamed('wire4','enabled',0)
        a.setnamed('wire1','x min',-(gx/2+width)*NM)
        np.testing.assert_allclose(a.getnamed('wire1','x max')/NM,-gx/2,atol=1e-6)
        read()
    O=np.zeros((len(ns),len(ns),2,2),complex)
    for j in range(1,len(ns)):
        for i in range(min(j,len(W))):
            if j<len(W) and W[i]-W[j]<25: continue
            if j>=len(W) and W[i]>105: continue
            O[j,i]=overlap(fields[j],fields[i],area)
    out=path(g,h,w)
    np.savez(out.with_suffix('.tmp.npz'),n=ns,O=O,W=W,C=C,gx=gx,gy=gy,h=h,wl=w)
    out.with_suffix('.tmp.npz').replace(out)

if __name__=='__main__':
    jobs=[q for q in CASES if not path(*q).exists()]
    if jobs:
        with start('MODE') as a:
            for q in jobs:
                if path(*q).exists(): continue
                print(time.ctime(),'start',q,flush=True)
                solve(a,*q)
                print(time.ctime(),'done',q,flush=True)
