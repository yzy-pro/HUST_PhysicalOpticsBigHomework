"""Offline checks and report figures for process screening."""
import json
import numpy as np
import pandas as pd
from archive import table
from checks import require, summarize
from compare import check_set, windows, differences
from geometry import HERE,device
from graphics import plt, BLUE, TEAL, ORANGE, FIGURES
from matplotlib.patches import Rectangle

def check_fde(kind):
    d=pd.read_csv(HERE/f'{kind}_band.csv',float_precision='round_trip')
    np.testing.assert_allclose(d.er_db,10*np.log10(d.target/d.residual),atol=1e-8)
    np.testing.assert_allclose(d.il_db,-10*np.log10(d.target+d.residual),atol=1e-9)
    np.testing.assert_allclose(d.pce,d.target/(d.target+d.residual),atol=1e-9)
    summary=summarize(d,['design','dh','gx','gy'],[1530,1550,1565])
    pd.testing.assert_frame_equal(summary,pd.read_csv(HERE/f'{kind}_summary.csv'))
    return summary

def verify():
    parts=[]
    for name in ('finalists_d15','finalists_d12','h_gpu_coarse','h_gpu_fine','p_gpu_fine','w_gpu'):
        d,_=table(name)
        if 'gpu' in name:
            meta=json.loads((HERE/f'{name}_runs.json').read_text())
            require(all(z['backend']=='GPU' for z in meta),'solver mismatch')
        parts.append(d)
    all_runs=pd.concat(parts,ignore_index=True)
    hp=check_set(all_runs,['P','H'],['N','V','X'],[15,12,10])
    cpu=table('finalists_d10_partial')[0].query("design=='P'")
    gpu=hp.query("design=='P' and xy==10")
    cols=['case','pol','lambda_nm']
    pair=cpu.merge(gpu,on=cols,suffixes=('_cpu','_gpu'),validate='1:1')
    require(len(pair)==216,'CPU and GPU samples do not align')
    delta=pair[cols].copy()
    for metric in ['er_db','il_db','pce','target','residual']:
        delta[metric]=pair[metric+'_gpu']-pair[metric+'_cpu']
    print('max absolute GPU-CPU',delta.iloc[:,3:].abs().max())
    delta.to_csv(HERE/'p_backend_deltas.csv',index=False)
    wide=check_set(all_runs,['W'],['N','V','X'],[12])
    windows(hp).to_csv(HERE/'hp_windows.csv',index=False)
    differences(hp,['case','xy'],'design','H','P').to_csv(HERE/'hp_pairs.csv',index=False)
    s=summarize(pd.concat([hp,wide]),['design','case','xy'],np.arange(1530,1566))
    s.to_csv(HERE/'process_fdtd.csv',index=False)
    print(s.groupby(['design','xy']).agg({'min_er_db':'min','max_il_db':'max','min_target':'min','basic':'sum','strict':'sum'}))
    for k in ('mix','wide'):
        print(check_fde(k).groupby('design').agg({'min_er_db':'min','max_il_db':'max','basic':'sum'}))
    for key in ('H','W'):
        for mesh in (2,4):
            z=pd.read_csv(HERE/f'stress_{key}_d{mesh}.csv')
            bad=z.pol.eq('ambiguous')
            require((bad==((z.te_high<=.9)|(z.te_low>=.1))).all(),'purity rule')
            require(z.loc[bad,['target','residual','er_db','il_db']].isna().all().all(),'unresolved ports')
            good=z[~bad]
            np.testing.assert_allclose(good.er_db,10*np.log10(good.target/good.residual),atol=1e-8)
            np.testing.assert_allclose(good.il_db,-10*np.log10(good.target+good.residual),atol=1e-9)
            require(len(good)+2*bad.sum()==(48 if mesh==4 else 6),'missing stress case')
    return s
def render(s):
    fig,axs=plt.subplots(1,2,figsize=(9.6,3.35),layout='constrained')
    for ax,key in zip(axs,'PH'):
        ax.axhline(20,color='#6C7483',ls='--',lw=1.2)
        for i,(case,col,label) in enumerate([('V',BLUE,'上层减薄，层间槽变宽'),('X',ORANGE,'上层增厚，横向槽变宽')]):
            v=s[(s.design==key)&(s.case==case)].sort_values('xy',ascending=False)
            ax.plot(range(3),v.min_er_db,marker=['o','s'][i],color=col,label=label,ms=6)
            for j,y in enumerate(v.min_er_db):
                ax.annotate(f'{y:.3f}',(j,y),ha='center',xytext=(0,8 if y>=20 else -15),
                            textcoords='offset points',color=col,fontsize=9)
        ax.set(ylim=(19.37,21.7),xlim=(-.3,2.3),xticks=range(3),xticklabels=['15','12','10'],
               xlabel='横向网格上限 (nm)',ylabel='最低消光比 (dB)',title=f'{key}    总长 {device(key).length/1000:.2f} μm')
        ax.grid(axis='y')
        ax.legend(loc='upper left',fontsize=8)
    save(fig,'process-grid')
    fig,axs=plt.subplots(1,2,figsize=(9.6,3.6),layout='constrained')
    for ax,k in zip(axs,['H','W']):
        d=device(k)
        gap=80 if k=='W' else 50
        for x0,x1,y0,y1,z0,z1 in d.boxes((0,gap,gap)).values():
            if z0<=-d.length/2-.5<=z1:
                ax.add_patch(Rectangle((x0,y0),x1-x0,y1-y0,color=TEAL if y0 else BLUE))
                ax.text((x0+x1)/2,(y0+y1)/2,'180 × 180',ha='center',va='center',fontsize=9,color='white')
        ax.text(0,92,str(gap),ha='center',va='center',fontweight='bold')
        ax.text(-135,180+gap/2,str(gap),ha='center',va='center',fontweight='bold')
        ax.set(aspect='equal',xlim=(-245,245),ylim=(-20,462),xlabel='横向 x (nm)',ylabel='高度 y (nm)',
               title=f'{k}   端口双槽 {gap} nm')
    save(fig,'process-ports')
def save(fig,name):
    fig.savefig(FIGURES/(name+'.pdf'),metadata={'CreationDate':None})
    fig.savefig(HERE/(name+'.png'),dpi=165)
    plt.close(fig)
if __name__=='__main__':render(verify())
