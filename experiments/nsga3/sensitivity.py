"""Assess all selected layouts against independent 20 nm longitudinal face errors."""
from selection import *
def run_study():
    tab=tables(CASES)
    rows=[]
    for key in 'RUABC':
        b=vector(key)
        Z=[]
        for i,j,k in itertools.product([-1,0,1],repeat=3):
            d=b.copy()
            d[3:7]+=[i,j-i,k-j,-k]
            assert d[3:6].min()>0 and sum(d[3:7])==sum(b[3:7])
            Z.append(d)
        for x,s in zip(Z,evaluate(np.array(Z),*tab)):
            off=np.cumsum(x[3:6]-b[3:6])*20
            rows.append([key,*off,*s])
    f=pd.DataFrame(rows,columns=['key','z1','z2','z3',*COLS[-6:]])
    f.to_csv(ROOT/'axial.csv',index=False)
    print(f.groupby('key').agg({'min_er':'min','max_il':'max','min_target':'min','film_er':'min'}))
    # One width changed at a time or combined, keeping the original length.
    rows=[]
    for key in 'RUABC':
        x=vector(key)
        widths=np.array([W[i] for i in x[:3]])
        Z=[]
        allowed=np.array([w for w in LEGAL if max(abs(np.array([W[i] for i in w])-widths))<=5])
        for w in allowed:
            y=x.copy()
            y[:3]=w
            Z.append(y)
        for y,f in zip(Z,evaluate(np.array(Z),*tab)):
            rows.append([key,*dims(y)[:3],*f])
    df=pd.DataFrame(rows,columns=['key','w1','w2','w3',*COLS[-6:]])
    df.to_csv(ROOT/'widths.csv',index=False)
    print(df.groupby('key').agg({'min_er':['min','count'],'max_il':'max','min_target':'min','film_er':'min'}))
if __name__=='__main__':run_study()
