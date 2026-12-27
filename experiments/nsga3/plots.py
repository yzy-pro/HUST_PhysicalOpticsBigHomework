from selection import *
from graphics import plt
from matplotlib.patches import Rectangle
plt.rcParams.update({'axes.spines.right':False,'axes.spines.top':False,'axes.titlelocation':'left',
                     'axes.titleweight':'bold','axes.titlesize':12})
colors=dict(A='#BA4E20',B='#00806D',C='#345EB1',U='#765695',R='#35485F')
def save(f,name):
    f.savefig(ROOT/(name+'.png'),dpi=152,bbox_inches='tight',pad_inches=.14)
    plt.close(f)
def shape():
    f,axs=plt.subplots(3,1,figsize=(10,6.7),layout='constrained')
    for ax,k in zip(axs,'ABC'):
        w1,w2,w3,t1,t2,t3,core,width,L=dims(vector(k))
        ends=np.r_[0,np.cumsum([t1,t2,t3])]/1000
        L=L/1000
        ax.add_patch(Rectangle((-.7,-205),L+1.4,180,fc='#445975'))
        ax.add_patch(Rectangle((ends[-1],-25-width),core/1000,width-180,fc=colors[k]))
        for i,w in enumerate([w1,w2,w3]):
            for left in [ends[i],L-ends[i+1]]:
                ax.add_patch(Rectangle((left,25),ends[i+1]-ends[i],w,fc=colors[k],edgecolor='white',lw=.75))
        for left in [-.7,L]:ax.add_patch(Rectangle((left,25),.7,180,fc='#445975'))
        ax.text(L/2,-114,f'中央段宽 {width} nm，长 {core/1000:.2f} μm',color='white',ha='center',va='center',fontsize=10)
        ax.text(L/2,100,f'入口级长   {t1/1000:.2f} / {t2/1000:.2f} / {t3/1000:.2f} μm',ha='center',va='center',color=colors[k],fontweight='bold')
        ax.set(xlim=(-.7,20.15),ylim=(-255,240),xticks=[0,ends[-1],L-ends[-1],L],yticks=[-205,0,205],ylabel='横向 (nm)')
        ax.set_title(f'{k}    三级宽度 {w1} → {w2} → {w3} nm      总长 {L:.2f} μm',color=colors[k])
    axs[-1].set_xlabel('距器件入口的距离 (μm)')
    f.suptitle('上层硅线俯视图   /   台阶长度与宽度共同优化',fontsize=15,fontweight='bold')
    f.supxlabel('标称厚度 180 nm，横向与层间间隙各 50 nm。出口镜像恢复，下层硅线未画出。',fontsize=9)
    save(f,'geometry')
def pareto():
    f,axs=plt.subplots(1,2,figsize=(11.8,4.7),layout='constrained')
    m=pd.read_csv(ROOT/'model.csv')
    for lab,name,color in [('pareto','单级上限 3.0 μm','#7EA1D2'),('short','单级上限 1.2 μm','#6CB9A6')]:
        d=pd.read_csv(ROOT/f'{lab}.csv').query('rank==0')
        for ax,y in zip(axs,['max_il','min_target']):
            ax.scatter(d.min_er,d[y],s=11,color=color,alpha=.72,label=name,edgecolor='none')
    for k in 'ABCUR':
        g=m[m.key==k]
        for j,(ax,y) in enumerate(zip(axs,[g.il.max(),g.target.min()])):
            point=(g.er.min(),y)
            ax.scatter(*point,s=65,ec='white',lw=.9,color=colors[k],marker='o' if k in 'ABC' else 'D',zorder=4)
            pos=({'B':(-7,-15),'C':(-7,-16),'A':(7,3),'R':(-12,5),'U':(6,3)} if j==0 else
                 {'B':(-12,6),'C':(-14,8),'A':(7,3),'R':(6,-11),'U':(6,-12)})[k]
            ax.annotate(k,point,xytext=pos,textcoords='offset points',color=colors[k],fontweight='bold',fontsize=10)
    axs[0].set_title('最大插损越低越好')
    axs[1].set_title('最低目标模功率占比越高越好')
    for ax,y in zip(axs,['最大插损 (dB)','目标模功率 / 入射功率 (%)']):
        ax.set(xlabel='最低消光比 (dB)',ylabel=y,xlim=(13.25,17.53))
        ax.margins(y=.14)
        ax.grid(axis='y')
    axs[0].legend(loc='upper left')
    f.suptitle('NSGA-II 的权衡结果   /   双模估算，72 个采样条件',fontsize=14,fontweight='bold')
    f.supxlabel('浅色点为各搜索范围内的非支配候选。圆点为本轮三维验证对象，菱形为既有方案。',fontsize=9)
    save(f,'front')
def errors():
    d=pd.read_csv(ROOT/'model.csv')
    f,axs=plt.subplots(1,3,figsize=(11,4.8),layout='constrained')
    from matplotlib.colors import TwoSlopeNorm
    for ax,k in zip(axs,'ABC'):
        z=d[d.key==k].groupby(['case','dh']).er.min().unstack().loc[['same','vertical','lateral','both']].values
        a=ax.imshow(z,norm=TwoSlopeNorm(20,15,34),cmap='RdBu',aspect='auto')
        for i,j in np.ndindex(z.shape):
            v=z[i,j]
            ax.text(j,i,f'{v:.2f}',ha='center',va='center',color='white' if v<17.2 or v>28 else '#19212c',fontweight='bold')
        ax.set(title=k,xticks=[0,1,2],xticklabels=['178','180','182'],xlabel='上层厚度 (nm)',
            yticks=np.arange(4),yticklabels=['50 / 50','50 / 52','52 / 50','52 / 52'] if k=='A' else [])
        ax.grid(False)
    axs[0].set_ylabel('横向 / 层间间隙 (nm)')
    f.colorbar(a,ax=axs,label='最低消光比 (dB)',ticks=[15,17,20,25,30,34],shrink=.88)
    f.suptitle('哪些误差组合最敏感？   /   双模估算',fontweight='bold',fontsize=14)
    f.supxlabel('每格取三个波长和两种输入的最小值。红色低于 20 dB，蓝色高于 20 dB。',fontsize=10)
    save(f,'errors')
def compare():
    d=pd.read_csv(ROOT/'comparison.csv')
    f,axs=plt.subplots(1,3,figsize=(12.2,4.7),layout='constrained')
    for i,(ax,field,title) in enumerate(zip(axs,['min_er','max_il','min_target_pct'],['最低消光比 (dB)','最大插损 (dB)','最低目标模功率占比 (%)'])):
        for j,k in enumerate('RUABC'):
            y=d[d.key==k].sort_values('gap_y')[field].values
            shift=.095 if i==1 else 0
            ax.plot([j-shift,j+shift],y,lw=2,color=colors[k],alpha=.65)
            for b,v in enumerate(y):
                ax.scatter(j+(2*b-1)*shift,v,s=63,color=colors[k] if b==0 else 'white',ec=colors[k],lw=1.8,zorder=3,marker='o' if b==0 else 's')
        ax.set(title=title,xticks=np.arange(5),xticklabels=list('RUABC'),xlim=(-.6,4.6))
        ax.grid(axis='y')
        ax.margins(y=.13)
    axs[0].axhline(20,color=colors['A'],lw=1.2,ls='--')
    axs[0].text(-.42,20.65,'20 dB 门槛',color=colors['A'],fontsize=9)
    f.suptitle('GPU 三维仿真   /   每组取 8 个波长和两种输入的最差值',fontweight='bold',fontsize=14)
    f.supxlabel('实心圆为标称尺寸，空心方块为上层厚度 178 nm、层间间隙 52 nm 的联合偏差。',fontsize=10)
    save(f,'results')
if __name__=='__main__':
    shape()
    pareto()
    errors()
    if (ROOT/'comparison.csv').exists():compare()
