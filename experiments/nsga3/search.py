"""NSGA-II on integer dimensions, with explicit Pareto dominance and crowding."""
from library import *
from numba import njit
# Genes: three width indices, three lengths in 20 nm, central length in 40 nm, central width index
LEGAL=np.array([q for q in itertools.combinations(range(1,len(W)),3)
                if min(-np.diff([180]+[W[i] for i in q]))>=25])
R=np.array([W.index(w) for w in [150,115,80]]+[52,52,52,326,C.index(195)])
U=np.array([*R[:3],23,20,129,290,C.index(200)])
COLS=['w1','w2','w3','t1','t2','t3','core','width','length','min_er','max_il','min_target','film_er','nom_il','nom_target']
def tables(cases):
    oo=[];nn=[];labels=[]
    for g,h,w in cases:
        with np.load(path(g,h,w)) as f:
            assert int(f['wl'])==w and int(f['h'])==h
            assert f['gx']==50+2*(g in ('lateral','both')) and f['gy']==50+2*(g in ('vertical','both'))
            np.testing.assert_array_equal(f['W'],W)
            np.testing.assert_array_equal(f['C'],C)
            oo.append(f['O'])
            nn.append(-2*np.pi*(f['n'][:,0]-f['n'][:,1])/w)
            labels.append(2 if g=='same' and h==0 else int(g=='same'))
    return np.stack(oo),np.stack(nn),np.array(labels)
@njit
def powers(x,O,N):
    l00,l01,l10,l11=1.+0j,0j,0j,1.+0j
    r00,r01,r10,r11=l00,l01,l10,l11
    prev=0
    for j in range(4):
        i=x[j] if j<3 else 17+x[7]
        a,b,c,d=O[i,prev,0,0],O[i,prev,0,1],O[i,prev,1,0],O[i,prev,1,1]
        z=np.exp(1j*N[i]*(20 if j<3 else 40)*x[j+3])
        l00,l01,l10,l11=z*(a*l00+b*l10),z*(a*l01+b*l11),c*l00+d*l10,c*l01+d*l11
        if j==3:z=1.+0j
        r00,r01,r10,r11=z*(r00*a.conjugate()+r01*b.conjugate()),r00*c.conjugate()+r01*d.conjugate(),z*(r10*a.conjugate()+r11*b.conjugate()),r10*c.conjugate()+r11*d.conjugate()
        prev=i
    return abs(r00*l00+r01*l10)**2,abs(r10*l00+r11*l10)**2,abs(r00*l01+r01*l11)**2,abs(r10*l01+r11*l11)**2
@njit
def evaluate(X,A,N,labels):
    out=np.empty((len(X),6))
    for i,x in enumerate(X):
        er,il,target,film,ni,nt=1e12,1.,1.,1e12,1.,1.
        for j in range(len(A)):
            s,t,u,v=powers(x,A[j],N[j])
            assert 0<s+t<1.00001 and 0<u+v<1.00001
            er=min(er,t/s,u/v)
            il=min(il,s+t,u+v)
            target=min(target,t,u)
            if labels[j]:
                film=min(film,t/s,u/v)
                if labels[j]==2:
                    ni=min(ni,t+s,u+v)
                    nt=min(nt,t,u)
        out[i,0]=10*np.log10(er)
        out[i,1]=-10*np.log10(il)
        out[i,2]=100*target
        out[i,3]=10*np.log10(film)
        out[i,4]=-10*np.log10(ni)
        out[i,5]=100*nt
    return out

def dims(x):
    return [*[W[j] for j in x[:3]],*(x[3:6]*20),x[6]*40,C[x[7]],sum(x[3:7])*40]
def encode(r):
    return np.array([W.index(r[k]) for k in COLS[:3]]+[int(r[k]//20) for k in COLS[3:6]]+[int(r.core//40),C.index(r.width)])
def frame(X,Y):
    return pd.DataFrame([[*dims(x),*y] for x,y in zip(X,Y)],columns=COLS)

@njit
def fronts(F):
    n=len(F)
    edges=np.zeros((n,n),np.uint8)
    cnt=np.zeros(n,np.int64)
    for i in range(n):
        for j in range(i):
            a,b=False,False
            for k in range(F.shape[1]):
                a=a or F[i,k]<F[j,k]
                b=b or F[i,k]>F[j,k]
            if a and not b:
                cnt[j]+=1
                edges[i,j]=1
            if b and not a:
                cnt[i]+=1
                edges[j,i]=1
    rank=np.full(n,-1)
    for level in range(n):
        idx=np.where(cnt==0)[0]
        if not len(idx):break
        for i in idx:
            rank[i]=level
            cnt[i]=-1
            for j in range(n):
                cnt[j]-=edges[i,j]
    return rank

def sort_pop(X,Y,size):
    F=Y[:,:3]*[-1,1,-1]
    rank=fronts(F)
    dist=np.zeros(len(X))
    for r in range(rank.max()+1):
        ix=np.where(rank==r)[0]
        if len(ix)<3:dist[ix]=np.inf
        else:
            for z in F.T:
                q=ix[np.argsort(z[ix])]
                spread=z[q[-1]]-z[q[0]]
                if spread>0:
                    dist[q[[0,-1]]]=np.inf
                    dist[q[1:-1]]+=(z[q[2:]]-z[q[:-2]])/spread
        if np.sum(rank<=r)>=size:break
    order=np.lexsort((-dist,rank))[:size]
    return X[order],Y[order],rank[order],dist[order]
def repair(Z,rng,upper=150):
    Z=np.rint(Z).astype(np.int64)
    # Euclidean projection onto legal width triples; only positive, joined sections
    err=((Z[:,None,:3]-LEGAL[None,:,:])**2).sum(axis=2)
    Z[:,:3]=LEGAL[err.argmin(axis=1)]
    Z[:,7]=np.clip(Z[:,7],0,len(C)-1)
    ts=np.clip(Z[:,3:6],20,upper)
    scale=np.minimum(1,265/np.maximum(1,ts.sum(axis=1)-60))
    Z[:,3:6]=20+np.floor((ts-20)*scale[:,None]+1e-9).astype(int)
    Z[:,6]=np.clip(Z[:,6],225,550-Z[:,3:6].sum(axis=1))
    return Z
def run(tab,seed,size=144,gens=100,upper=150):
    rng=np.random.default_rng(seed)
    X=rng.integers(20,min(upper+1,100),size=(size,8))
    X[:,:3]=LEGAL[rng.integers(len(LEGAL),size=size)]
    X[:,6]=rng.integers(225,450,size=size)
    X[:,7]=rng.integers(len(C),size=size)
    X=repair(X,rng,upper)
    X[0]=R
    if upper>=129:X[1]=U
    Y=evaluate(X,*tab)
    X,Y,rank,dist=sort_pop(X,Y,size)
    history=[]
    for gen in range(gens):
        a,b=rng.integers(size,size=(2,size*4))
        winners=np.where((rank[a]<rank[b])|((rank[a]==rank[b])&(dist[a]>dist[b])),a,b)
        p,q=np.split(X[winners].astype(float),2)
        # Uniform recombination on categorical dimensions, simulated binary on lengths
        z=np.where(rng.random(p.shape)<.5,p,q)
        r=rng.random((len(p),4))
        beta=np.where(r<.5,2*r,1/(2-2*r))**(1/6)
        z[:,3:7]=.5*((1+beta)*z[:,3:7]+(1-beta)*(p[:,3:7]+q[:,3:7]-z[:,3:7]))
        z+=(rng.random(z.shape)<.24)*rng.normal(size=z.shape)*[1,1,1,9,9,9,12,1]
        jump=rng.random(len(z))<.12
        z[jump,:3]=LEGAL[rng.integers(len(LEGAL),size=jump.sum())]
        Z=repair(z,rng,upper)
        _,keep=np.unique(np.vstack([X,Z]),axis=0,return_index=True)
        Z=Z[np.sort(keep[keep>=size]-size)[:size]]
        y=evaluate(Z,*tab)
        X,Y,rank,dist=sort_pop(np.vstack([X,Z]),np.vstack([Y,y]),size)
        history.append((seed,gen+1,len(Z),sum(rank==0),Y[:,0].max(),Y[:,1].min(),Y[:,2].max()))
    return X,Y,history
def optimize(cases,label,seeds=4,upper=150):
    tab=tables(cases)
    pops=[];hist=[]
    for seed in range(seeds):
        X,Y,h=run(tab,seed,upper=upper)
        pops.append(X)
        hist.extend(h)
        print(seed,h[-1],flush=True)
    X=np.unique(np.vstack(pops),axis=0)
    Y=evaluate(X,*tab)
    df=frame(X,Y)
    df['rank']=fronts(Y[:,:3]*[-1,1,-1])
    df.sort_values('min_er',ascending=False).to_csv(ROOT/f'{label}.csv',index=False)
    pd.DataFrame(hist,columns=['seed','generation','new','front_size','er_best','il_best','target_best']).to_csv(ROOT/f'{label}_history.csv',index=False)
    print('REFS',frame([R,U],evaluate(np.array([R,U]),*tab)).round(5).to_string(index=False))
    f=df[df['rank']==0].sort_values('min_er',ascending=False)
    print('front',len(f),f.iloc[::max(1,len(f)//12)].round(5).to_string(index=False))
    return f
if __name__=='__main__':
    if 'early' in sys.argv:
        qs=[q for q in CASES if path(*q).exists()]
        print(qs)
        optimize(qs,'early',2)
    else:
        optimize(CASES,'pareto')
        optimize(CASES,'short',upper=60)
