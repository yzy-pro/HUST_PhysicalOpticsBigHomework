"""New 2 nm MODE checks at intermediate errors for all three candidates."""
from selection import *
def solve(a,wl,h,step=4,cores=(),widths=(),gx=50,gy=50):
    a.newproject()
    setup_fde(a,step)
    for i in range(1,5):
        obj='wire'+str(i)
        a.setnamed(obj,'x',(-1 if i in [1,2] else 1)*(90+gx/2)*NM)
        if i in [1,4]:
            a.setnamed(obj,'y span',(180+h)*NM)
            a.setnamed(obj,'y',(270+gy+h/2)*NM)
            np.testing.assert_allclose(a.getnamed(obj,'y min')/NM,180+gy,atol=1e-5)
    a.select('FDE')
    a.setanalysis('wavelength',wl*NM)
    _,te,port,axes,area=extract(a)
    assert min(te)<.1 and max(te)>.9
    prev=[port[np.argmax(te)],port[np.argmin(te)]]
    links=[]; ns=[]
    def read():
        n,_,f,grid,_=extract(a)
        assert n[0]>n[1]>1.444
        for x,y in zip(axes,grid):
            np.testing.assert_allclose(x,y,atol=1e-15,rtol=0)
        links.append(overlap(f,prev,area))
        ns.append(n)
        return f
    for w in widths:
        a.switchtolayout()
        a.setnamed('wire4','x max',(gx/2+w)*NM)
        np.testing.assert_allclose(a.getnamed('wire4','x span')/NM,w,atol=1e-5)
        prev=read()
    for dx1,dx3 in cores:
        a.switchtolayout()
        a.setnamed('wire4','enabled',0)
        a.setnamed('wire1','x min',-(gx/2+180+dx1)*NM)
        a.setnamed('wire3','x max',(gx/2+180+dx3)*NM)
        np.testing.assert_allclose([a.getnamed('wire1','x max')/NM,a.getnamed('wire3','x min')/NM],[-gx/2,gx/2],atol=1e-6)
        read()
    return dict(wl=wl,h=h,n=ns,A=links,cores=cores,widths=widths,step=step,gx=gx,gy=gy)


F=ROOT/'holdout'
F.mkdir(exist_ok=True)
def jobs():
    for label in 'BAC':
        for h,gx,gy in [(-1,50,51),(1,51,50)]:
            for w in [1530,1565,1550]:
                yield F/f'{label}_{h}_{w}.npz',label,h,gx,gy,w
def run():
    todo=[q for q in jobs() if not q[0].exists()]
    if todo:
        with start('MODE') as a:
            for dest,k,h,gx,gy,w in todo:
                cfg=json.loads((ROOT/f'{k}.json').read_text())
                z=solve(a,w,h,step=2,cores=[(cfg['dx1'],0)],widths=cfg['widths'],gx=gx,gy=gy)
                np.savez(dest,**z)
                print(time.ctime(),dest.name,flush=True)
    rows=[]
    for dest,k,h,gx,gy,w in jobs():
        cfg=json.loads((ROOT/f'{k}.json').read_text())
        with np.load(dest) as m:
            assert m['h']==h and m['wl']==w and m['step']==2 and m['gx']==gx and m['gy']==gy
            np.testing.assert_array_equal(m['widths'],cfg['widths'])
            np.testing.assert_array_equal(m['cores'],[[cfg['dx1'],0]])
            M=m['A']; n=m['n']
            pp=np.eye(2,dtype=complex)
            ds=[np.diag(np.exp(-2j*np.pi*d*(v-v[1])/w)) for d,v in zip(cfg['steps']+[cfg['core']],n)]
            for j in range(4):pp=ds[j]@M[j]@pp
            for j in reversed(range(4)):
                pp=M[j].conj().T@pp
                if j:pp=ds[j-1]@pp
            p=abs(pp)**2
            for j,pol in enumerate(['TE','TM']):
                t,s=p[1-j,j],p[j,j]
                assert 0<t+s<=1.00001
                rows.append((k,h,gx,gy,w,pol,10*np.log10(t/s),-10*np.log10(s+t),t*100))
    d=pd.DataFrame(rows,columns=['key','dh','gx','gy','wl','pol','er','il','target'])
    d.to_csv(ROOT/'holdout.csv',index=False)
    print(d.groupby(['key','dh']).agg({'er':'min','il':'max','target':'min'}))
if __name__=='__main__':run()
