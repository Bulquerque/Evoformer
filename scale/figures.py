"""Print figures for the matched CPU experiment."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import pandas as pd
import numpy as np
from .analyze import HERE,REAL,SIM

OUT=HERE.parent/'manuscrito'
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False,
                     'axes.spines.left':False,'axes.spines.bottom':False,'xtick.major.size':0,'ytick.major.size':0})
def dec(x,d=3):
    return f'{x:.{d}f}'.replace('.',',')


def save(fig,name):
    fig.tight_layout(pad=.7)
    fig.savefig(OUT/(name+'.png'),dpi=280)
    plt.close(fig)


def build():
    s=pd.read_csv(HERE/'scores.csv')
    r=pd.read_csv(HERE/'repeat_scores.csv')
    c=pd.read_csv(HERE/'contrasts.csv')
    w=s[s.budget==3].pivot(index='task',columns='arm',values='rmse')
    w=w.loc[REAL+SIM,['original','credito','filtro','marginal','grade']]
    w.columns=['Original','Crédito','Filtro','Conjunta','Grade']
    w.index=['RAND','Fair','Cattaneo','RACD','Friedman','Curva','Interação','Híbrida']
    w.index.name='Tarefa'
    w.map(lambda x:dec(x,5)).to_csv(OUT/'cpu.csv')
    fig,axes=plt.subplots(1,2,figsize=(6.55,2.85),sharey=True)
    for ax,b in zip(axes,[1,3]):
        for data,marker,label,offset in [(s,'o','Principal',-.09),(r,'s','Repetição',.09)]:
            v=data[data.budget==b].pivot(index='task',columns='arm',values='rmse').loc[REAL]
            x=(v.marginal/v.original-1)*100
            ax.scatter(x,np.arange(4)+offset,marker=marker,color='black' if marker=='o' else '.48',label=label)
        ax.axvline(0,c='.5',ls=':',lw=1)
        ax.set_yticks(range(4),REAL)
        ax.set_xlim(-.78,.78)
        ax.set_ylim(3.5,-.5)
        ax.set_xticks([-.6,-.3,0,.3,.6])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda t,_:dec(t,1)))
        ax.set_title(f'{b} s de CPU',fontsize=10)
        ax.grid(axis='y',alpha=.18)
        ax.set_xlabel('Variação do RMSE (%)')
    axes[0].legend(loc='upper left',bbox_to_anchor=(0,-.21),frameon=False,ncol=2)
    save(fig,'timing')
    fig,axes=plt.subplots(1,2,figsize=(6.5,2.8))
    for ax,panel,title in zip(axes,['real','simulation'],['Bases empíricas','Simulações']):
        v=c[(c.panel==panel)&(c.metric=='rmse')&(c.budget==3)].set_index('arm')
        v=v.loc[['credito','filtro','marginal']].effect
        ax.axvline(0,c='.6',lw=1)
        ax.barh(range(3),v,height=.35,color=['.5','.65','.18'])
        ax.set_yticks(range(3),['Crédito','Filtro','Conjunta'])
        ax.set_ylim(2.6,-.6)
        ax.set_xlim(*((-.53,.32) if panel=='real' else (-8,10)))
        ax.set_xticks([-.4,-.2,0,.2] if panel=='real' else [-6,-3,0,3,6,9])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda t,_:dec(t,1)))
        for i,val in enumerate(v):
            ax.text(val,i,' '+dec(val,2)+' ',va='center',ha='left' if val>=0 else 'right')
        ax.set_title(title,fontsize=10)
        ax.set_xlabel('Variação do RMSE (%)')
    save(fig,'components')
    d=pd.read_csv(HERE/'folds.csv')
    d=d[(d.budget==3)&(d.arm=='marginal')].groupby('task').eligible.sum().loc[REAL+SIM]
    e=pd.read_csv(HERE/'edits.csv')
    t=e.groupby('task').agg(proposals=('gain','size'),positive=('reward',lambda x:(x>0).sum()),
                            accepted=('accepted','sum')).loc[REAL+SIM]
    t['eligible']=d
    t.to_csv(HERE/'mechanism.csv')
    fig,ax=plt.subplots(figsize=(6.5,3.05))
    for j,(k,label,color) in enumerate([('positive','Crédito positivo','.55'),('accepted','Substituição do líder','.12')]):
        a=100*t[k]/t.proposals
        ax.bar(np.arange(8)+(j-.5)*.36,a,.36,label=label,color=color)
    ax.set_xticks(range(8),w.index,rotation=25,ha='right')
    ax.axvline(3.5,ls=':',lw=.8,c='.4')
    ax.set_ylabel('Alterações (%)')
    ax.legend(frameon=False,fontsize=8)
    save(fig,'operators')


if __name__=='__main__':
    build()
