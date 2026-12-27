"""Fixed stack, same thickness offset at both ports and through the device."""
from library import ROOT, np, NM, pd, json, sys, start
import lumerical_fdtd as fd
from lum_geometry import API
ENGINE=API.parents[1]/'bin/fdtd-engine.exe'
from lum_geometry import wires
import time,subprocess,shutil
DATA=ROOT/'runs'
DATA.mkdir(exist_ok=True)
def design(key):
    if key.endswith('gap'):return dict(design(key[:-3]),gap_y=52)
    return json.loads((ROOT/f'{key}.json').read_text())

def candidate(key,h):
    c=design(key)
    ts,L=c['steps'],c['core']
    assert len(ts)==3 and all(t%20==0 and 400<=t<=3000 for t in ts)
    assert L%40==0 and 9000<=L and L+2*sum(ts)<=22000
    assert 0<=c['dx1']<=30 and c['dx3']==0
    return dict(**c,dh=h,length=L+2*sum(ts),gap=50)

def geometry(c):
    y0=180+c.get('gap_y',50)
    ts,L,H=c['steps'],c['core'],180+c['dh']
    WS=c['widths']
    assert 175<=H<=185 and min(WS)>=80 and min(-np.diff([180]+WS))>=25
    for sign,side in [(-1,'in'),(1,'out')]:
        for i,w in enumerate(WS):
            t=ts[i]
            z=sign*((c['length']-t)/2-sum(ts[:i]))
            yield dict(name=f'corner_{side}_{i}',index=3.476,x=(25+w/2)*NM,y=(y0+H/2)*NM,
                       z=z*NM,x_span=w*NM,y_span=H*NM,z_span=t*NM)
    for i in [1,3]:
        d=c['dx'+str(i)]
        if not d:continue
        for sign,side in [(-1,'in'),(1,'out')]:
            # Unmodified lead all the way to the inner edge of the last step.
            wire=list(wires(50))[i-1]
            wire['name']+=f'_{side}'
            if i==1:wire.update(y=(y0+H/2)*NM,y_span=H*NM)
            span=sum(ts)+4400
            yield dict(**wire,z=sign*(L+span)*NM/2,z_span=span*NM)

def check(a,c):
    y0=180+c.get('gap_y',50)
    for b in geometry(c):
        for k in ['x','y','z','x_span','y_span','z_span']:
            np.testing.assert_allclose(a.getnamed(b['name'],k.replace('_',' ')),b[k],rtol=0,atol=1e-15)
    for side,sign in [('in',-1),('out',1)]:
        edge=c['length']/2
        for j,t in enumerate(c['steps']):
            obj=f'corner_{side}_{j}'
            faces=sorted([sign*a.getnamed(obj,k)/NM for k in ['z min','z max']])
            np.testing.assert_allclose(faces,[edge-t,edge],atol=1e-6,rtol=0)
            edge-=t
        assert edge==c['core']/2
    for i in [1,2,3]:
        d=c.get('dx'+str(i),0)
        x=(-1 if i!=3 else 1)
        x1,x2=sorted([x*25,x*(205+d)])
        y1,y2=(y0,y0+180+c['dh']) if i==1 else (0,180)
        dims=[a.getnamed('wire'+str(i),k)/NM for k in ['x min','x max','y min','y max']]
        np.testing.assert_allclose(dims,[x1,x2,y1,y2],atol=1e-5,rtol=0)
        if d:
            np.testing.assert_allclose(a.getnamed('wire'+str(i),'z span')/NM,c['core'],atol=1e-5)
    for s,side,face in [(-1,'in','z max'),(1,'out','z min')]:
        x=[a.getnamed('wire4_'+side,k)/NM for k in ['x min','x max','y min','y max',face]]
        np.testing.assert_allclose(x,[25,205,y0,y0+180+c['dh'],s*c['length']/2],atol=1e-6,rtol=0)
        for i in [1,3]:
            if c['dx'+str(i)]:
                np.testing.assert_allclose(a.getnamed(f'wire{i}_{side}',face)/NM,s*c['core']/2,atol=1e-6)

def tag(key,h,p,d=10):
    return f'{key}_{h:+d}_{p}_d{d}'
def trial(a,key,h,p,d=10):
    c=candidate(key,h)
    k=tag(key,h,p,d)
    done=DATA/(k+'.json')
    if done.exists():
        assert json.loads(done.read_text())['config']==c
        return
    assert shutil.disk_usage(ROOT).free>3e9
    print('start',k,c,time.ctime(),flush=True)
    a.newproject()
    fd.build(a,p,c['length'],d,20,False)
    for obj in ['wire1','wire4_in','wire4_out']:
        y0=180+c.get('gap_y',50)
        if y0!=230:a.setnamed(obj,'y min',y0*NM)
        a.setnamed(obj,'y max',(y0+180+h)*NM)
    for i in [1,3]:
        diff=c['dx'+str(i)]
        if diff:
            a.setnamed(f'wire{i}','z span',c['core']*NM)
            a.setnamed(f'wire{i}','x min' if i==1 else 'x max',(-1 if i==1 else 1)*(205+diff)*NM)
    for b in geometry(c):a.addrect(**b)
    check(a,c)
    f=DATA/(k+'.fsp')
    a.save(str(f))
    with (DATA/(k+'.log')).open('w') as out:
        subprocess.run([str(ENGINE),'-gpu',str(f)],cwd=DATA,creationflags=subprocess.CREATE_NO_WINDOW,
                       stdout=out,stderr=subprocess.STDOUT,timeout=1500,check=True)
    a.load(str(f))
    check(a,c)
    status=int(a.getresult('FDTD','status'))
    log=(DATA/(k+'_p0.log')).read_bytes()
    assert status==2 and b'NVIDIA GeForce RTX 4060' in log and b'Simulation completed successfully' in log
    rec=dict(config=c,status=status,pol=p,device='GPU')
    for q in 'xyz':
        axis=a.getresult('FDTD',q).ravel()/NM
        rec[q+'_cells']=len(axis)-1
        rec['min_d'+q]=float(np.diff(axis).min())
        if q=='z':
            edges=[sign*(c['core']/2+sum(c['steps'][::-1][:j])) for sign in [-1,1] for j in range(4)]
            rec['edge_error_nm']=float(np.min(abs(axis[:,None]-edges),axis=0).max())
            assert rec['edge_error_nm']<1e-5
    for side in ['in','out']:
        off=abs(float(a.getdata(side+'plane','z')))/NM-c['length']/2
        assert abs(off-900)<1e-5
    fd.OUT=DATA
    fd.export_plane(a,p,'outplane',k,status)
    x=pd.read_csv(DATA/(k+'.csv'))
    np.testing.assert_allclose(x.lambda_nm,np.arange(1400,1701,5),atol=1e-6,rtol=0)
    x=x[x.lambda_nm.round().between(1530,1565)]
    assert len(x)==8 and np.isfinite(x.to_numpy()).all() and x.input_leak.max()<.01
    assert (x.target+x.residual+x.reflected<1.001).all() and (x.reflected>=0).all()
    print(k,'min ER, max IL, min target',x.er_db.min(),x.il_db.max(),x.target.min(),time.ctime(),flush=True)
    done.write_text(json.dumps(rec,indent=2))
    a.newproject()
if __name__=='__main__':
    with start('FDTD') as a:
        for arg in sys.argv[1:]:
            key,h,*rest=arg.split(':')
            for p in ['TM','TE']:trial(a,key,int(h),p,int(rest[0]) if rest else 10)
