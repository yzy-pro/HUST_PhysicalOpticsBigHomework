"""Compare matched FDTD cases, applying the same checks to old and new raw data."""
from library import *
from gpu import candidate, DATA, tag
def read(k,h,p):
    stem=(DATA if '--runs' in sys.argv else ROOT/'data')/tag(k,h,p)
    meta=json.loads(stem.with_suffix('.json').read_text())
    assert meta['pol']==p and meta['device']=='GPU' and meta['status']==2
    c=candidate(k,h)
    cfg=meta['config'].copy()
    if 'pitch' in cfg:
        cfg['steps']=[cfg.pop('pitch')]*3
    assert cfg==c
    assert c.get('gap_y',50)==(52 if k.endswith('gap') else 50)
    assert meta['edge_error_nm']<1.e-5 and meta['z_cells']==(c['length']+4800)//20
    assert [meta['x_cells'],meta['y_cells']]==[76,78]
    np.testing.assert_allclose([meta['min_d'+q] for q in 'xyz'],[10,10,20],atol=1.e-6,rtol=0)
    if '--runs' in sys.argv:
        assert stem.with_suffix('.fsp').stat().st_size>1e6
        log=Path(str(stem)+'_p0.log').read_bytes()
        assert b'Simulation completed successfully' in log and b'NVIDIA GeForce RTX 4060' in log
    s=pd.read_csv(stem.with_suffix('.csv'))
    np.testing.assert_allclose(s.lambda_nm,np.arange(1400,1701,5),atol=1e-5,rtol=0)
    s.lambda_nm=s.lambda_nm.round().astype(int)
    x=s[s.lambda_nm.between(1530,1565)].copy()
    assert len(x)==8 and (x.status==2).all() and np.isfinite(x.to_numpy()).all()
    assert x.input_leak.max()<.01 and (x[['incident','residual','target','net_flux']]>0).all().all()
    for side in ['in','out']:
        assert (x[side+'planeTE_TE_fraction']>.9).all() and (x[side+'planeTM_TE_fraction']<.1).all()
    total=x.target+x.residual
    np.testing.assert_allclose(x.er_db,10*np.log10(x.target/x.residual),atol=1.e-8)
    np.testing.assert_allclose(x.il_db,-10*np.log10(total),atol=1.e-9)
    np.testing.assert_allclose(x.pce,x.target/total,atol=1.e-9)
    assert (x.reflected>=0).all() and (x.net_flux+x.reflected<=1.001).all() and (total+x.reflected<=1.001).all()
    return x.assign(design=k[0],dh=h,gy=c.get('gap_y',50),pol=p,flux_difference=x.net_flux-total,
                    passed=(x.er_db>20)&(x.il_db<=.40))
