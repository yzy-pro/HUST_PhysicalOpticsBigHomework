"""Select distinct-length designs and verify their model with direct matrix multiplication."""
from search import *
def save(key,r):
    cfg=dict(steps=[int(r[k]) for k in ['t1','t2','t3']],widths=[int(r[k]) for k in ['w1','w2','w3']],core=int(r.core),dx1=int(r.width-180),dx3=0)
    file=ROOT/f'{key}.json'
    if file.exists():assert json.loads(file.read_text())==cfg
    else:file.write_text(json.dumps(cfg,indent=2))
    print(key,cfg)
def choose():
    # Reproduce first two preliminary runs while full library is built.
    for n,limit,label in [(7,150,'early'),(12,60,'pre_short')]:
        if not (ROOT/f'{label}.csv').is_file():optimize(CASES[:n],label,2,limit)
    a=pd.read_csv(ROOT/'early.csv').iloc[0]
    save('A',a)
    pool=pd.read_csv(ROOT/'pre_short.csv').query('rank==0 and t1>=800 and t2>=800 and t3>=800 and t1!=t2 and t2!=t3 and t3!=t1')
    b=pool.nlargest(1,'min_target').iloc[0]
    save('B',b)
    if (ROOT/'pareto.csv').exists():
        front=pd.read_csv(ROOT/'pareto.csv').query('rank==0 and t1!=t2 and t2!=t3 and t1!=t3')
        pool=front.query('t1>=800 and t2>=800 and t3>=800')
        save('C',pool.nlargest(1,'min_target').iloc[0])
def vector(key):
    if key=='R':return R
    if key=='U':return U
    c=json.loads((ROOT/f'{key}.json').read_text())
    return np.array([W.index(w) for w in c['widths']]+[t//20 for t in c['steps']]+[c['core']//40,C.index(c['dx1']+180)])
def independent(x,A,N):
    P=np.eye(2,dtype=complex)
    idx=[0,*x[:3],len(W)+x[7]]
    for i,j,t in zip(idx,idx[1:],list(20*x[3:6])+[40*x[6]]):
        P=np.diag([np.exp(1j*t*N[j]),1])@A[j,i]@P
    for k in (3,2,1,0):
        i,j=idx[k+1],idx[k]
        P=A[i,j].conj().T@P
        if k:P=np.diag([np.exp(1j*20*x[k+2]*N[j]),1])@P
    return abs(P)**2
def check(cases,keys,export=False):
    assert len(W)==17 and len(LEGAL)==56
    tab=tables(cases)
    rows=[]
    for key in keys:
        x=vector(key)
        scores=evaluate(np.array([x]),*tab)[0]
        for (g,h,w),A,N in zip(cases,tab[0],tab[1]):
            P=independent(x,A,N)
            np.testing.assert_allclose(P,np.array(powers(x,A,N)).reshape(2,2).T,atol=1.e-11,rtol=0)
            for i,p in enumerate(['TE','TM']):
                t,s=P[1-i,i],P[i,i]
                rows.append([key,g,h,w,p,10*np.log10(t/s),-10*np.log10(t+s),100*t])
        print(key,np.round(scores,6))
    m=pd.DataFrame(rows,columns=['key','case','dh','wl','pol','er','il','target'])
    if export:
        m.to_csv(ROOT/'model.csv',index=False)
    return m
if __name__=='__main__':
    choose()
    cases=[q for q in CASES if path(*q).exists()]
    print('condition count',len(cases)*2)
    keys=['R','U','A','B']+(['C'] if (ROOT/'C.json').exists() else [])
    print(check(cases,keys,len(cases)==36).groupby(['key','case']).er.min())
